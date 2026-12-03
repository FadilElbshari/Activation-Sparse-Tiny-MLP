`default_nettype none

// mlp_buffers: weights stored in a circular shift chain, loaded feature-major, no address decoder
module mlp_buffers #(
    parameter N_NEUR = 2,
    parameter N_IN = 8,
    parameter INT4_EN = 1,
    parameter WBITS = 8
)(
    input wire clk,
    input wire rst_n,
    input wire [7:0] data,
    input wire load_w,
    input wire start,
    input wire last,
    input wire int4_mode,
    input wire rotate,
    input wire invalidate,
    output wire [7:0] w_head,
    output wire full,
    output wire err
);

    // number of weights and load counter constants
    localparam N_W = N_NEUR * N_IN;
    localparam PW = $clog2(N_W + 1);

    localparam [PW-1:0] W_ZERO = 0;
    localparam [PW-1:0] W_ONE = 1;
    localparam [PW-1:0] W_TWO = 2;
    localparam [PW-1:0] W_FULL = N_W;

    // chain[0] is the head, hi_nib holds the INT4 high nibble for the next cycle
    reg [WBITS-1:0] chain [0:N_W-1];
    reg [PW-1:0] count;
    reg hi_pending;
    reg [3:0] hi_nib;

    wire use_int4 = (INT4_EN == 1) && int4_mode;

    // both nibbles sign-extended to 8 bits
    wire [7:0] lo8 = {{4{data[3]}}, data[3:0]};
    wire [7:0] hi8 = {{4{hi_nib[3]}}, hi_nib};
    wire _unused = &{lo8, hi8, 1'b0};

    // reject a bad byte: INT8 into a 4-bit store, too many weights, or LAST not completing the set
    wire [PW-1:0] base = start ? W_ZERO : count;
    wire [PW-1:0] next = use_int4 ? (base + W_TWO) : (base + W_ONE);
    wire bad = ((WBITS == 4) && !use_int4) || (next > W_FULL) || (last && (next != W_FULL));
    wire take = load_w && !bad;
    assign err = load_w && bad;

    // what enters the tail this cycle: new byte, pending high nibble, or the rotated head
    reg shift_en;
    reg [WBITS-1:0] tail_in;
    always @(*) begin
        shift_en = 1'b0;
        tail_in = chain[0];
        if (take) begin
            shift_en = 1'b1;
            tail_in = use_int4 ? lo8[WBITS-1:0] : data[WBITS-1:0];
        end else if (hi_pending) begin
            shift_en = 1'b1;
            tail_in = hi8[WBITS-1:0];
        end else if (rotate) begin
            shift_en = 1'b1;
            tail_in = chain[0];
        end
    end

    // the chain itself (no reset to keep the flip-flops small)
    integer k;
    always @(posedge clk) begin
        if (shift_en) begin
            for (k = 0; k < N_W - 1; k = k + 1)
                chain[k] <= chain[k + 1];
            chain[N_W - 1] <= tail_in;
        end
    end

    // load counter
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            count <= W_ZERO;
            hi_pending <= 1'b0;
            hi_nib <= 4'd0;
        end else begin
            hi_pending <= take && use_int4;
            if (take) begin
                count <= next;
                hi_nib <= data[7:4];
            end
            if (invalidate)
                count <= W_ZERO;
        end
    end

    assign full = (count == W_FULL);

    // head weight sign-extended to 8 bits
    generate
        if (WBITS == 8) begin : full_width
            assign w_head = chain[0];
        end else begin : nibble
            assign w_head = {{4{chain[0][3]}}, chain[0]};
        end
    endgenerate

endmodule