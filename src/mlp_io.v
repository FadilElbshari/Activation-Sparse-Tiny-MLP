`default_nettype none

module mlp_io
    #(
        parameter N_NEUR  = 2,   // number of neurons (result bytes to read)
        parameter N_IN    = 8,   // features per inference (sizes skip_cnt)
        parameter INT4_EN = 1    // 0 = baseline: INT4 precision is rejected
    )(
        input  wire                      clk,
        input  wire                      rst_n,

        // Tiny Tapeout pins
        input  wire [7:0]                ui_in,
        input  wire [7:0]                uio_in,
        output wire [7:0]                uo_out,
        output wire [7:0]                uio_out,
        output wire [7:0]                uio_oe,

        // byte and flags, straight from the pins
        output wire [7:0]                data,
        output wire                      start,
        output wire                      last,

        // 1-cycle command pulses
        output wire                      load_w,      // weight byte (only when not busy)
        output wire                      load_x,      // feature byte
        output wire                      run,
        output wire                      clear,
        output wire                      write_cmd,   // CONFIG or LOAD_W byte
        output wire                      read_cmd,
        output wire                      err,         // invalid precision code

        // config register
        output reg                       int4_mode,
        output reg                       zero_skip_en,
        output reg  [3:0]                shift,

        // read side
        output wire [$clog2(N_NEUR)-1:0] rd_sel,      // neuron whose result is on the bus
        input  wire [7:0]                y_byte,
        input  wire [$clog2(N_IN+1)-1:0] skip_cnt,

        // status from the other modules
        input  wire                      busy,
        input  wire                      ready,
        input  wire                      done,
        input  wire                      error,
        input  wire                      saturated
    );

    localparam [2:0] OP_NOP    = 3'd0;
    localparam [2:0] OP_CONFIG = 3'd1;
    localparam [2:0] OP_LOAD_W = 3'd2;
    localparam [2:0] OP_LOAD_X = 3'd3;
    localparam [2:0] OP_RUN    = 3'd4;
    localparam [2:0] OP_READ   = 3'd5;
    localparam [2:0] OP_CLEAR  = 3'd6;
    localparam [2:0] OP_DIAG   = 3'd7;

    localparam SW  = $clog2(N_IN + 1);     // skip_cnt width
    localparam NSW = $clog2(N_NEUR);       // neuron index width
    localparam RW  = $clog2(N_NEUR + 2);   // read pointer width (counts 0..N_NEUR+1)
    localparam [RW-1:0] R_ZERO = 0;
    localparam [RW-1:0] R_ONE  = 1;
    localparam [RW-1:0] R_SKIP = N_NEUR;   // read byte N_NEUR is the skip count

    // ---------------- VALID edge ----------------
    reg  valid_q;    // VALID, synchronised
    reg  valid_d;    // one cycle later
    wire strobe = valid_q && !valid_d;     // one pulse per command

    wire [2:0] op   = ui_in[7:5];
    wire [1:0] prec = ui_in[4:3];
    wire prec_ok    = (prec == 2'b10) || ((prec == 2'b01) && (INT4_EN == 1));

    assign data  = uio_in;
    assign start = ui_in[0];
    assign last  = ui_in[1];

    assign load_w    = strobe && (op == OP_LOAD_W) && !busy;
    assign load_x    = strobe && (op == OP_LOAD_X);
    assign run       = strobe && (op == OP_RUN);
    assign clear     = strobe && (op == OP_CLEAR);
    assign read_cmd  = strobe && (op == OP_READ);
    assign write_cmd = strobe && ((op == OP_CONFIG) || (op == OP_LOAD_W));
    assign err       = strobe && (op == OP_CONFIG) && !busy && !prec_ok;

    // ---------------- read pointer ----------------
    reg [RW-1:0] rd_ptr;     // byte on the bus in READ mode
    reg          rd_fresh;   // the next READ starts at byte 0
    reg          rd_valid;   // the byte on the bus is a valid result

    assign rd_sel = rd_ptr[NSW-1:0];

    wire [7:0] skip8   = {{(8-SW){1'b0}}, skip_cnt};
    wire [7:0] rd_byte = (rd_ptr < R_SKIP)  ? y_byte :
                         (rd_ptr == R_SKIP) ? skip8  : 8'd0;

    // ---------------- registers ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_q      <= 1'b0;
            valid_d      <= 1'b0;
            int4_mode    <= 1'b0;
            zero_skip_en <= 1'b1;
            shift        <= 4'd0;
            rd_ptr       <= R_ZERO;
            rd_fresh     <= 1'b1;
            rd_valid     <= 1'b0;
        end else begin
            valid_q <= ui_in[2];
            valid_d <= valid_q;

            if (strobe && (op == OP_CONFIG) && !busy && prec_ok) begin
                int4_mode    <= (prec == 2'b01);
                shift        <= uio_in[3:0];
                zero_skip_en <= uio_in[4];
            end

            if (strobe)
                rd_valid <= (op == OP_READ) && done;

            if (run || clear)
                rd_fresh <= 1'b1;

            if (read_cmd) begin
                rd_ptr   <= (start || rd_fresh) ? R_ZERO : (rd_ptr + R_ONE);
                rd_fresh <= 1'b0;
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
                     ready};       // [0]

    wire _unused = &{OP_NOP, 1'b0};

endmodule