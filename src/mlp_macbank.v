`default_nettype none

// mlp_macbank: one shared bit-serial MAC, saturating accumulators and the ReLU/shift/clip output stage
module mlp_macbank #(
    parameter N_NEUR = 2,
    parameter N_IN = 8,
    parameter ACCW = 16
)(
    input wire clk,
    input wire rst_n,

    // one-cycle control pulses from mlp_ctrl
    input wire clear,
    input wire take_x,
    input wire prod_start,
    input wire bit_step,
    input wire bit_last,
    input wire acc_add,
    input wire skip_inc,
    input wire [$clog2(N_NEUR)-1:0] n_sel,
    input wire int4_mode,

    // data
    input wire [7:0] x_in,
    input wire [7:0] w_in,
    input wire [3:0] shift,
    input wire [$clog2(N_NEUR)-1:0] rd_sel,

    output wire [7:0] y_byte,
    output reg [$clog2(N_IN+1)-1:0] skip_cnt,
    output reg saturated
);

    // accumulator limits
    localparam [ACCW-1:0] ACC_MAX = (1 << (ACCW-1)) - 1;
    localparam [ACCW-1:0] ACC_MIN = (1 << (ACCW-1));
    localparam [ACCW-1:0] ZERO = 0;

    // serial multiplier: {A,Q} is the product register, Q starts as the weight, subtract on the sign bit
    reg [7:0] x_r;
    reg [8:0] A;
    reg [7:0] Q;

    wire [8:0] x9 = {x_r[7], x_r};
    wire [8:0] addend = Q[0] ? x9 : 9'd0;
    wire [8:0] a_sum = bit_last ? (A - addend) : (A + addend);

    // finished product: {A,Q} after 8 steps (INT8) or {A,Q[7:4]} after 4 steps (INT4)
    wire [ACCW:0] prod = int4_mode ? {{(ACCW-12){A[8]}}, A, Q[7:4]} : {{(ACCW-15){A[7]}}, A[7:0], Q};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_r <= 8'd0;
            A <= 9'd0;
            Q <= 8'd0;
        end else begin
            if (take_x)
                x_r <= x_in;
            if (prod_start) begin
                A <= 9'd0;
                Q <= w_in;
            end else if (bit_step) begin
                A <= {a_sum[8], a_sum[8:1]};
                Q <= {a_sum[0], Q[7:1]};
            end
        end
    end

    // accumulators with saturation (one extra sum bit to detect overflow)
    reg [ACCW-1:0] acc [0:N_NEUR-1];

    wire [ACCW-1:0] acc_cur = acc[n_sel];
    wire [ACCW:0] sum = {acc_cur[ACCW-1], acc_cur} + prod;
    wire pos_ovf = (sum[ACCW] == 1'b0) && (sum[ACCW-1] == 1'b1);
    wire neg_ovf = (sum[ACCW] == 1'b1) && (sum[ACCW-1] == 1'b0);

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < N_NEUR; k = k + 1)
                acc[k] <= ZERO;
            skip_cnt <= 0;
            saturated <= 1'b0;
        end else if (clear) begin
            for (k = 0; k < N_NEUR; k = k + 1)
                acc[k] <= ZERO;
            skip_cnt <= 0;
            saturated <= 1'b0;
        end else begin
            if (acc_add) begin
                if (pos_ovf)
                    acc[n_sel] <= ACC_MAX;
                else if (neg_ovf)
                    acc[n_sel] <= ACC_MIN;
                else
                    acc[n_sel] <= sum[ACCW-1:0];
                if (pos_ovf || neg_ovf)
                    saturated <= 1'b1;
            end
            if (skip_inc)
                skip_cnt <= skip_cnt + 1'b1;
        end
    end

    // output stage: ReLU, then shift, then clip to 0..127
    wire [ACCW-1:0] acc_rd = acc[rd_sel];
    wire [ACCW-1:0] relu = acc_rd[ACCW-1] ? ZERO : acc_rd;
    wire [ACCW-1:0] shifted = relu >> shift;
    assign y_byte = (shifted > 127) ? 8'd127 : shifted[7:0];

endmodule