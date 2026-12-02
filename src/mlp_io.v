`default_nettype none

module mlp_io
    #(
        parameter N_NEUR  = 4,
        parameter N_IN    = 8,
        parameter INT4_EN = 1
    )(
        input  wire                      clk,
        input  wire                      rst_n,

        // Tiny Tapeout pins
        input  wire [7:0]                ui_in,
        input  wire [7:0]                uio_in,
        output wire [7:0]                uo_out,
        output wire [7:0]                uio_out,
        output wire [7:0]                uio_oe,

        // to mlp_buffers (1-cycle pulses, data/start/last valid at the same time)
        output reg  [7:0]                data,
        output reg                       load_w,
        output reg                       load_x,
        output reg                       start,
        output reg                       last,

        // config register (to mlp_buffers and mlp_macbank)
        output reg                       int4_mode,
        output reg                       zero_skip_en,
        output reg  [3:0]                shift,

        // to mlp_ctrl (1-cycle pulses)
        output reg                       run,
        output reg                       clear,
        output reg                       write_cmd,   // a CONFIG / LOAD_W / LOAD_X byte arrived
        output reg                       read_cmd,    // a READ byte was requested
        output reg                       err,         // invalid precision code

        // status and results from the other modules
        input  wire                      busy,
        input  wire                      done,
        input  wire                      error,
        input  wire                      saturated,
        input  wire [N_NEUR*8-1:0]       y,
        input  wire [$clog2(N_IN+1)-1:0] skip_cnt
    );

    localparam [2:0] OP_NOP    = 3'd0;
    localparam [2:0] OP_CONFIG = 3'd1;
    localparam [2:0] OP_LOAD_W = 3'd2;
    localparam [2:0] OP_LOAD_X = 3'd3;
    localparam [2:0] OP_RUN    = 3'd4;
    localparam [2:0] OP_READ   = 3'd5;
    localparam [2:0] OP_CLEAR  = 3'd6;
    localparam [2:0] OP_DIAG   = 3'd7;

    localparam SW = $clog2(N_IN + 1);
    localparam RW = $clog2(N_NEUR + 2);
    localparam [RW-1:0] R_ZERO = 0;
    localparam [RW-1:0] R_ONE  = 1;
    localparam [RW-1:0] R_SKIP = N_NEUR;

    // ---------------- input sync and VALID edge ----------------
    reg [7:0] ui_q;      // ui_in, one cycle late
    reg [7:0] uio_q;     // uio_in, one cycle late
    reg       valid_d;   // VALID one more cycle late

    wire [2:0] op     = ui_q[7:5];
    wire [1:0] prec   = ui_q[4:3];
    wire       strobe = ui_q[2] && !valid_d;   // rising edge of VALID: one per command

    // CONFIG precision: 10 = INT8, 01 = INT4 (only if INT4_EN)
    wire prec_ok = (prec == 2'b10) || ((prec == 2'b01) && (INT4_EN == 1));

    // ---------------- read side ----------------
    reg  [RW-1:0] rd_ptr;     // next byte to read
    reg  [7:0]    rd_byte;    // byte on the bus in READ mode
    reg           rd_valid;   // rd_byte holds a fresh result byte

    wire [RW-1:0] rd_index = ui_q[0] ? R_ZERO : rd_ptr;           // START restarts at byte 0
    wire [N_NEUR*8-1:0] y_shifted = y >> {rd_index, 3'b000};       // byte rd_index moved to [7:0]
    wire [7:0] skip8 = {{(8-SW){1'b0}}, skip_cnt};                 // skip count as a byte
    wire [7:0] rd_next = (rd_index < R_SKIP)  ? y_shifted[7:0] :
                         (rd_index == R_SKIP) ? skip8 : 8'd0;
    wire _unused = &{y_shifted[N_NEUR*8-1:8], 1'b0};               // upper bytes are not needed

    // ---------------- registers ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ui_q         <= 8'd0;
            uio_q        <= 8'd0;
            valid_d      <= 1'b0;
            data         <= 8'd0;
            start        <= 1'b0;
            last         <= 1'b0;
            load_w       <= 1'b0;
            load_x       <= 1'b0;
            run          <= 1'b0;
            clear        <= 1'b0;
            write_cmd    <= 1'b0;
            read_cmd     <= 1'b0;
            err          <= 1'b0;
            int4_mode    <= 1'b0;
            zero_skip_en <= 1'b1;
            shift        <= 4'd0;
            rd_ptr       <= R_ZERO;
            rd_byte      <= 8'd0;
            rd_valid     <= 1'b0;
        end else begin
            ui_q    <= ui_in;
            uio_q   <= uio_in;
            valid_d <= ui_q[2];

            // pulses are low unless a command sets them below
            load_w    <= 1'b0;
            load_x    <= 1'b0;
            run       <= 1'b0;
            clear     <= 1'b0;
            write_cmd <= 1'b0;
            read_cmd  <= 1'b0;
            err       <= 1'b0;

            if (strobe) begin
                data  <= uio_q;
                start <= ui_q[0];
                last  <= ui_q[1];
                if (op != OP_READ)
                    rd_valid <= 1'b0;

                case (op)
                    OP_CONFIG: begin
                        write_cmd <= 1'b1;
                        if (!busy) begin
                            if (prec_ok) begin
                                int4_mode    <= (prec == 2'b01);
                                shift        <= uio_q[3:0];
                                zero_skip_en <= uio_q[4];
                            end else begin
                                err <= 1'b1;
                            end
                        end
                    end
                    OP_LOAD_W: begin
                        write_cmd <= 1'b1;
                        if (!busy) load_w <= 1'b1;
                    end
                    OP_LOAD_X: begin
                        write_cmd <= 1'b1;
                        if (!busy) load_x <= 1'b1;
                    end
                    OP_RUN: begin
                        run <= 1'b1;
                    end
                    OP_READ: begin
                        read_cmd <= 1'b1;
                        rd_byte  <= rd_next;
                        rd_ptr   <= rd_index + R_ONE;
                        rd_valid <= done;
                    end
                    OP_CLEAR: begin
                        clear    <= 1'b1;
                        rd_ptr   <= R_ZERO;
                        rd_byte  <= 8'd0;
                    end
                    OP_NOP, OP_DIAG: begin
                        // nothing to do
                    end
                    default: begin
                    end
                endcase
            end
        end
    end

    // ---------------- pins ----------------
    wire read_mode = (op == OP_READ);
    wire diag_mode = (op == OP_DIAG);

    assign uio_oe  = (read_mode || diag_mode) ? 8'hFF : 8'h00;
    assign uio_out = diag_mode ? 8'hA5 : (read_mode ? rd_byte : 8'h00);

    assign uo_out = {1'b0,         // [7] unused
                     int4_mode,    // [6]
                     saturated,    // [5]
                     rd_valid,     // [4]
                     error,        // [3]
                     done,         // [2]
                     busy,         // [1]
                     !busy};       // [0] ready

endmodule