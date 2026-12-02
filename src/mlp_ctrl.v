`default_nettype none

module mlp_ctrl
    #(
        parameter N_NEUR    = 2,   // number of neurons
        parameter N_IN      = 8,   // features per inference
        parameter ZERO_SKIP = 1    // 0 = baseline: never skip
    )(
        input  wire                      clk,
        input  wire                      rst_n,

        // command pulses from mlp_io
        input  wire                      run,
        input  wire                      clear,
        input  wire                      write_cmd,     // CONFIG or LOAD_W byte
        input  wire                      load_x,        // feature byte
        input  wire                      read_cmd,      // READ byte
        input  wire                      ext_err,       // error pulse from mlp_io or mlp_buffers
        input  wire                      last,          // LAST flag of the byte
        input  wire                      x_zero,        // the feature byte is 0

        // settings and status from other modules
        input  wire                      zero_skip_en,
        input  wire                      int4_mode,
        input  wire                      w_full,        // a full set of weights is loaded

        // to mlp_buffers
        output wire                      rotate,
        output wire                      invalidate,

        // to mlp_macbank
        output wire                      mac_clear,
        output wire                      take_x,
        output wire                      prod_start,
        output wire                      bit_step,
        output wire                      bit_last,
        output wire                      acc_add,
        output wire                      skip_inc,
        output reg  [$clog2(N_NEUR)-1:0] n,             // current neuron

        // status
        output wire                      busy,          // an inference is in progress
        output wire                      ready,         // a command or feature byte can be sent now
        output reg                       done,          // results are ready to read
        output reg                       error          // sticky error flag
    );

    localparam [2:0] IDLE   = 3'd0;
    localparam [2:0] WAIT_X = 3'd1;   // waiting for the next feature byte
    localparam [2:0] LOADW  = 3'd2;   // load the weight into the multiplier
    localparam [2:0] BITS   = 3'd3;   // shift-add steps
    localparam [2:0] ACC    = 3'd4;   // add the product to the neuron's accumulator
    localparam [2:0] SKIP   = 3'd5;   // zero feature: rotate past its weights

    localparam [$clog2(N_IN):0]   N_IN_C   = N_IN;
    localparam [$clog2(N_NEUR):0] N_NEUR_C = N_NEUR;

    reg [2:0]                state;
    reg [$clog2(N_IN)-1:0]   i;       // current feature
    reg [2:0]                k;       // current weight bit

    wire [$clog2(N_IN):0]   i_plus1 = i + 1'b1;
    wire [$clog2(N_NEUR):0] n_plus1 = n + 1'b1;
    wire i_last = (i_plus1 == N_IN_C);
    wire n_last = (n_plus1 == N_NEUR_C);
    wire k_last = int4_mode ? (k == 3'd3) : (k == 3'd7);

    wire skip_now = (ZERO_SKIP == 1) && zero_skip_en && x_zero;
    wire x_ok     = load_x && (state == WAIT_X);
    wire run_ok   = run && (state == IDLE) && w_full;

    // outputs that only depend on the state
    assign busy       = (state != IDLE);
    assign ready      = (state == IDLE) || (state == WAIT_X);
    assign rotate     = (state == LOADW) || (state == SKIP);
    assign prod_start = (state == LOADW);
    assign bit_step   = (state == BITS);
    assign bit_last   = (state == BITS) && k_last;
    assign acc_add    = (state == ACC);
    assign take_x     = x_ok && !skip_now;
    assign skip_inc   = x_ok && skip_now;
    assign mac_clear  = run_ok || clear;
    assign invalidate = clear && busy;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            i     <= 0;
            n     <= 0;
            k     <= 3'd0;
            done  <= 1'b0;
            error <= 1'b0;
        end else if (clear) begin
            state <= IDLE;
            i     <= 0;
            n     <= 0;
            k     <= 3'd0;
            done  <= 1'b0;
            error <= 1'b0;
        end else begin
            case (state)
                IDLE: begin
                    if (run_ok) begin
                        state <= WAIT_X;
                        i     <= 0;
                        done  <= 1'b0;
                    end
                end
                WAIT_X: begin
                    if (load_x) begin
                        n     <= 0;
                        state <= skip_now ? SKIP : LOADW;
                    end
                end
                LOADW: begin
                    k     <= 3'd0;
                    state <= BITS;
                end
                BITS: begin
                    if (k_last)
                        state <= ACC;
                    else
                        k <= k + 1'b1;
                end
                ACC, SKIP: begin
                    if (n_last) begin                // this feature is finished
                        n <= 0;
                        if (i_last) begin
                            state <= IDLE;
                            done  <= 1'b1;
                        end else begin
                            i     <= i + 1'b1;
                            state <= WAIT_X;
                        end
                    end else begin                   // next neuron
                        n     <= n + 1'b1;
                        state <= (state == ACC) ? LOADW : SKIP;
                    end
                end
                default: begin
                    state <= IDLE;
                end
            endcase

            // anything illegal sets the sticky error flag
            if (ext_err
                || (run && busy)
                || (run && !busy && !w_full)
                || (write_cmd && busy)
                || (load_x && (state != WAIT_X))
                || (x_ok && last && !i_last)
                || (read_cmd && !done))
                error <= 1'b1;
        end
    end

endmodule
