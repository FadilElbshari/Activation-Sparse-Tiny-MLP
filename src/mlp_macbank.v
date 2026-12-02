`default_nettype none

module mlp_macbank 
    #(
        parameter N_NEUR = 2,    // number of neurons
        parameter N_IN   = 8,    // inputs per neuron (sizes skip_cnt)
        parameter ACCW   = 16    // accumulator width (16 or more)
    )(
        input  wire                        clk,
        input  wire                        rst_n,

        // control from mlp_ctrl (1-cycle pulses)
        input  wire                        clear,       // zero accumulators, skip count, saturated
        input  wire                        take_x,      // x_r <= x_in (feature is not skipped)
        input  wire                        prod_start,  // A <= 0, Q <= w_in
        input  wire                        bit_step,    // one shift-add step
        input  wire                        bit_last,    // this step is the weight's sign bit
        input  wire                        acc_add,     // add the product to acc[n_sel]
        input  wire                        skip_inc,    // a feature was skipped
        input  wire [$clog2(N_NEUR)-1:0]   n_sel,       // neuron being accumulated
        input  wire                        int4_mode,   // product is 4-bit weight x 8-bit input

        // data
        input  wire [7:0]                  x_in,        // feature byte from the bus
        input  wire [7:0]                  w_in,        // head weight from mlp_buffers
        input  wire [3:0]                  shift,       // output right shift
        input  wire [$clog2(N_NEUR)-1:0]   rd_sel,      // neuron to read out

        output wire [7:0]                  y_byte,      // result of neuron rd_sel, 0..127
        output reg  [$clog2(N_IN+1)-1:0]   skip_cnt,    // skipped features in this inference
        output reg                         saturated    // an accumulator hit its limit
    );

    localparam [ACCW-1:0] ACC_MAX = (1 << (ACCW-1)) - 1;   // 0111...1
    localparam [ACCW-1:0] ACC_MIN = (1 << (ACCW-1));       // 1000...0
    localparam [ACCW-1:0] ZERO    = 0;

    // ---------------- serial multiplier ----------------
    reg [7:0] x_r;   // feature (held while skipping)
    reg [8:0] A;     // upper part of the product
    reg [7:0] Q;     // weight bits, shifted out one per step; lower product bits shift in

    wire [8:0] x9     = {x_r[7], x_r};                 // x sign-extended to 9 bits
    wire [8:0] addend = Q[0] ? x9 : 9'd0;
    wire [8:0] a_sum  = bit_last ? (A - addend) : (A + addend);

    // finished product, sign-extended to ACCW+1 bits
    //   INT8: 8 steps -> product is {A, Q}  (fits in 16 bits)
    //   INT4: 4 steps -> product is {A, Q[7:4]}
    wire [ACCW:0] prod = int4_mode ? {{(ACCW-12){A[8]}}, A, Q[7:4]}
                                   : {{(ACCW-15){A[7]}}, A[7:0], Q};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_r <= 8'd0;
            A   <= 9'd0;
            Q   <= 8'd0;
        end else begin
            if (take_x)
                x_r <= x_in;
            if (prod_start) begin
                A <= 9'd0;
                Q <= w_in;
            end else if (bit_step) begin
                A <= {a_sum[8], a_sum[8:1]};   // arithmetic shift right of {A, Q}
                Q <= {a_sum[0], Q[7:1]};
            end
        end
    end

    // ---------------- accumulators ----------------
    reg [ACCW-1:0] acc [0:N_NEUR-1];

    wire [ACCW-1:0] acc_cur = acc[n_sel];
    wire [ACCW:0]   sum     = {acc_cur[ACCW-1], acc_cur} + prod;   // one extra bit to see overflow
    wire pos_ovf = (sum[ACCW] == 1'b0) && (sum[ACCW-1] == 1'b1);
    wire neg_ovf = (sum[ACCW] == 1'b1) && (sum[ACCW-1] == 1'b0);

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < N_NEUR; k = k + 1)
                acc[k] <= ZERO;
            skip_cnt  <= 0;
            saturated <= 1'b0;
        end else if (clear) begin
            for (k = 0; k < N_NEUR; k = k + 1)
                acc[k] <= ZERO;
            skip_cnt  <= 0;
            saturated <= 1'b0;
        end else begin
            if (acc_add) begin
                if (pos_ovf)      acc[n_sel] <= ACC_MAX;
                else if (neg_ovf) acc[n_sel] <= ACC_MIN;
                else              acc[n_sel] <= sum[ACCW-1:0];
                if (pos_ovf || neg_ovf)
                    saturated <= 1'b1;
            end
            if (skip_inc)
                skip_cnt <= skip_cnt + 1'b1;
        end
    end

    // ---------------- output stage: ReLU -> shift -> clip ----------------
    wire [ACCW-1:0] acc_rd  = acc[rd_sel];
    wire [ACCW-1:0] relu    = acc_rd[ACCW-1] ? ZERO : acc_rd;
    wire [ACCW-1:0] shifted = relu >> shift;
    assign y_byte = (shifted > 127) ? 8'd127 : shifted[7:0];

endmodule