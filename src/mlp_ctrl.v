`default_nettype none

module mlp_ctrl 
    #(
        parameter N_IN = 8
    )(
        input  wire                    clk,
        input  wire                    rst_n,

        input  wire                    run,
        input  wire                    clear,
        input  wire                    write_cmd,  // a CONFIG / LOAD_W / LOAD_X byte arrived
        input  wire                    read_cmd,   // a READ byte was requested
        input  wire                    ext_err,    // error pulse from mlp_buffers or mlp_io

        // from mlp_macbank
        input  wire                    mac_done,   // y is valid

        // to mlp_buffers and mlp_macbank
        output reg  [2:0] idx,        // which input is being processed
        output wire                    mac_clear,  // clear the macbank
        output wire                    step,       // process input idx
        output wire                    finish,     // compute y

        // status
        output wire                    busy,
        output reg                     done,       // results are ready to read
        output reg                     error       // sticky error flag
    );

    localparam [2:0] IDLE    = 3'd0;
    localparam [2:0] CLR     = 3'd1;   // clear the macbank
    localparam [2:0] COMPUTE = 3'd2;   // one step per cycle
    localparam [2:0] FINISH  = 3'd3;   // one finish pulse
    localparam [2:0] WAIT    = 3'd4;   // wait for the macbank's done

    localparam [$clog2(N_IN):0] N_STEPS = N_IN;

    reg [2:0] state;
    wire [$clog2(N_IN):0] idx_plus1 = idx + 1'b1;   // one bit wider, so it can reach N_IN

    // outputs that only depend on the state
    assign busy      = (state != IDLE);
    assign mac_clear = (state == CLR) || clear;
    assign step      = (state == COMPUTE);
    assign finish    = (state == FINISH);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            idx   <= 0;
            done  <= 1'b0;
            error <= 1'b0;
        end else if (clear) begin
            state <= IDLE;
            idx   <= 0;
            done  <= 1'b0;
            error <= 1'b0;
        end else begin
            case (state)
                IDLE: begin
                    if (run) begin
                        state <= CLR;
                        done  <= 1'b0;
                    end
                end
                CLR: begin
                    idx   <= 0;
                    state <= COMPUTE;
                end
                COMPUTE: begin
                    if (idx_plus1 == N_STEPS)   // this was the last input
                        state <= FINISH;
                    else
                        idx <= idx + 1'b1;
                end
                FINISH: begin
                    state <= WAIT;
                end
                WAIT: begin
                    if (mac_done) begin
                        state <= IDLE;
                        done  <= 1'b1;
                    end
                end
                default: begin
                    state <= IDLE;
                end
            endcase

            // anything illegal sets the sticky error flag
            if (ext_err || (run && busy) || (write_cmd && busy) || (read_cmd && !done))
                error <= 1'b1;
        end
    end

endmodule