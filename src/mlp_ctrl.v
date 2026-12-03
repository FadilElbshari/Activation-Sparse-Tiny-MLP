`default_nettype none

// mlp_ctrl: runs one inference feature by feature (SKIP for zero features) and keeps the status flags
module mlp_ctrl #(
    parameter N_NEUR = 2,
    parameter N_IN = 8,
    parameter ZERO_SKIP = 1
)(
    input wire clk,
    input wire rst_n,

    // command pulses from mlp_io
    input wire run,
    input wire clear,
    input wire write_cmd,
    input wire load_x,
    input wire read_cmd,
    input wire ext_err,
    input wire last,
    input wire x_zero,

    // settings and status from the other blocks
    input wire zero_skip_en,
    input wire int4_mode,
    input wire w_full,

    // to mlp_buffers
    output wire rotate,
    output wire invalidate,

    // to mlp_macbank
    output wire mac_clear,
    output wire take_x,
    output wire prod_start,
    output wire bit_step,
    output wire bit_last,
    output wire acc_add,
    output wire skip_inc,
    output reg [$clog2(N_NEUR)-1:0] n,

    // status
    output wire busy,
    output wire ready,
    output reg done,
    output reg error
);

    // states
    localparam [2:0] IDLE = 3'd0;
    localparam [2:0] WAIT_X = 3'd1;
    localparam [2:0] LOADW = 3'd2;
    localparam [2:0] BITS = 3'd3;
    localparam [2:0] ACC = 3'd4;
    localparam [2:0] SKIP = 3'd5;

    localparam [$clog2(N_IN):0] N_IN_C = N_IN;
    localparam [$clog2(N_NEUR):0] N_NEUR_C = N_NEUR;

    // feature counter i, neuron counter n, weight bit counter k
    reg [2:0] state;
    reg [$clog2(N_IN)-1:0] i;
    reg [2:0] k;

    wire [$clog2(N_IN):0] i_plus1 = i + 1'b1;
    wire [$clog2(N_NEUR):0] n_plus1 = n + 1'b1;
    wire i_last = (i_plus1 == N_IN_C);
    wire n_last = (n_plus1 == N_NEUR_C);
    wire k_last = int4_mode ? (k == 3'd3) : (k == 3'd7);

    wire skip_now = (ZERO_SKIP == 1) && zero_skip_en && x_zero;
    wire x_ok = load_x && (state == WAIT_X);
    wire run_ok = run && (state == IDLE) && w_full;

    // outputs decoded from the state
    assign busy = (state != IDLE);
    assign ready = (state == IDLE) || (state == WAIT_X);
    assign rotate = (state == LOADW) || (state == SKIP);
    assign prod_start = (state == LOADW);
    assign bit_step = (state == BITS);
    assign bit_last = (state == BITS) && k_last;
    assign acc_add = (state == ACC);
    assign take_x = x_ok && !skip_now;
    assign skip_inc = x_ok && skip_now;
    assign mac_clear = run_ok || clear;
    assign invalidate = clear && busy;

    // state machine
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            i <= 0;
            n <= 0;
            k <= 3'd0;
            done <= 1'b0;
            error <= 1'b0;
        end else if (clear) begin
            state <= IDLE;
            i <= 0;
            n <= 0;
            k <= 3'd0;
            done <= 1'b0;
            error <= 1'b0;
        end else begin
            case (state)
                IDLE: begin
                    if (run_ok) begin
                        state <= WAIT_X;
                        i <= 0;
                        done <= 1'b0;
                    end
                end
                WAIT_X: begin
                    if (load_x) begin
                        n <= 0;
                        state <= skip_now ? SKIP : LOADW;
                    end
                end
                LOADW: begin
                    k <= 3'd0;
                    state <= BITS;
                end
                BITS: begin
                    if (k_last)
                        state <= ACC;
                    else
                        k <= k + 1'b1;
                end
                ACC, SKIP: begin
                    if (n_last) begin
                        n <= 0;
                        if (i_last) begin
                            state <= IDLE;
                            done <= 1'b1;
                        end else begin
                            i <= i + 1'b1;
                            state <= WAIT_X;
                        end
                    end else begin
                        n <= n + 1'b1;
                        state <= (state == ACC) ? LOADW : SKIP;
                    end
                end
                default: begin
                    state <= IDLE;
                end
            endcase

            // anything illegal sets the sticky error flag (cleared by CLEAR or reset)
            if (ext_err || (run && busy) || (run && !busy && !w_full) || (write_cmd && busy)
                || (load_x && (state != WAIT_X)) || (x_ok && last && !i_last) || (read_cmd && !done))
                error <= 1'b1;
        end
    end

endmodule