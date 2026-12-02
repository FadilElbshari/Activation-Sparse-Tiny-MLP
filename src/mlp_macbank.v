`default_nettype none

module mlp_macbank
    #(    
        parameter N_NEUR    = 4,    // number of neurons
        parameter N_IN      = 8,    // inputs per neuron (sizes skip_cnt)
        parameter ACCW      = 20,   // accumulator width
        parameter ZERO_SKIP = 1     // 0 = baseline: no skip hardware)
    )(
        input wire signed [N_IN-1:0] x,
        input wire signed [N_NEUR*N_IN-1:0] w_col,

        input wire clk,     // system clock signal
        input wire clear,   // system clear signal
        input wire rst_n, // system reset signal (active low)

        input wire step,        
        input wire finish,
        input wire zero_skip_en,
        input wire [3:0] shift,


        output wire [N_NEUR*N_IN-1:0] y,
        output reg [3:0] skip_cnt,
        output reg saturated,
        output reg done
    );

    // The following is shared for all neurons
    wire skip_now = (ZERO_SKIP == 1) && zero_skip_en && (x == 8'd0); // if all inputs are 0 then skip all neurons' calculations

    reg signed [7:0] x_r;       // reg value for x, only updated when no skip occurs
    reg              v_r;       // makes sure the value isnt added twice if a skip occurs
    reg              finish_d;  // finish delayed 1 cycle so the last product reaches acc

    wire [N_NEUR-1:0] sat_hit;  // per neuron, this cycle's add saturated

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_r       <= 8'd0;
            v_r       <= 1'b0;
            finish_d  <= 1'b0;
            skip_cnt  <= 0;
            saturated <= 1'b0;
            done      <= 1'b0;
        end else if (clear) begin
            v_r       <= 1'b0;
            finish_d  <= 1'b0;
            skip_cnt  <= 0;
            saturated <= 1'b0;
            done      <= 1'b0;
        end else begin
            v_r      <= 1'b0;
            finish_d <= finish;
            done     <= finish_d;

            if (step) begin
                if (skip_now) begin
                    skip_cnt <= skip_cnt + 1'b1;   // x_r and weights hold their values
                end else begin
                    x_r <= x;
                    v_r <= 1'b1;
                end
            end

            if (sat_hit != 0)
                saturated <= 1'b1;
        end
    end

    // The following is one block per neuron
    localparam [ACCW-1:0] ACC_MAX = (1 << (ACCW-1)) - 1;   // 0111...1 signed representation
    localparam [ACCW-1:0] ACC_MIN = (1 << (ACCW-1));       // 1000...0 signed representation
    localparam [ACCW-1:0] ZERO    = 0;

    genvar n;
    generate
        for (n = 0; n < N_NEUR; n = n + 1) begin : neuron

            reg signed [7:0]      w_r;
            reg signed [ACCW-1:0] acc;   // running sum
            reg        [7:0]      y_r;

            // multiply-accumulate with saturation
            wire signed [ACCW-1:0] prod = x_r * w_r;   // sized to ACCW so the add below lines up
            wire signed [ACCW:0] sum  = acc + prod;   // one extra bit to detect overflow
            wire pos_ovf = (sum[ACCW] == 1'b0) && (sum[ACCW-1] == 1'b1);
            wire neg_ovf = (sum[ACCW] == 1'b1) && (sum[ACCW-1] == 1'b0);
            assign sat_hit[n] = v_r && (pos_ovf || neg_ovf);

            // ReLU -> shift -> clip to 0..127
            wire [ACCW-1:0] relu    = acc[ACCW-1] ? ZERO : acc;
            wire [ACCW-1:0] shifted = relu >> shift;
            wire [7:0]      y_next  = (shifted > 127) ? 8'd127 : shifted[7:0];

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    w_r <= 8'd0;
                    acc <= ZERO;
                    y_r <= 8'd0;
                end else if (clear) begin
                    acc <= ZERO;
                    y_r <= 8'd0;
                end else begin
                    if (step && !skip_now)
                        w_r <= w_col[n*8+7 : n*8];

                    if (v_r) begin
                        if (pos_ovf)      acc <= ACC_MAX;
                        else if (neg_ovf) acc <= ACC_MIN;
                        else              acc <= sum[ACCW-1:0];
                    end

                    if (finish_d)
                        y_r <= y_next;
                end
            end

            assign y[n*8+7 : n*8] = y_r;
        end
    endgenerate
endmodule