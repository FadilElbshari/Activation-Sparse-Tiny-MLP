`default_nettype none

module mlp_buffers
    #(
        parameter N_NEUR  = 2,   // number of neurons
        parameter N_IN    = 8,   // inputs per neuron
        parameter INT4_EN = 1,   // 0 = baseline: INT8 loads only
        parameter WBITS   = 8    // stored weight width: 8, or 4 (then only INT4 loads are allowed)
    )(
        input  wire       clk,
        input  wire       rst_n,
        input  wire [7:0] data,        // the byte on the bus
        input  wire       load_w,      // 1-cycle pulse: data is a weight byte
        input  wire       start,       // this byte begins a new set of weights
        input  wire       last,        // this byte must complete the set
        input  wire       int4_mode,   // weights are packed 2 per byte
        input  wire       rotate,      // move the head weight to the tail
        input  wire       invalidate,  // a run was stopped half way: the chain is no longer aligned
        output wire [7:0] w_head,      // current weight, sign-extended to 8 bits
        output wire       full,        // a complete, aligned set of weights is loaded
        output wire       err          // bad load byte (it is ignored)
    );

    localparam N_W = N_NEUR * N_IN;          // number of weights
    localparam PW  = $clog2(N_W + 1);        // counter width (counts 0..N_W)

    localparam [PW-1:0] W_ZERO = 0;
    localparam [PW-1:0] W_ONE  = 1;
    localparam [PW-1:0] W_TWO  = 2;
    localparam [PW-1:0] W_FULL = N_W;

    reg [WBITS-1:0] chain [0:N_W-1];   // chain[0] is the head
    reg [PW-1:0]    count;             // weights loaded since START
    reg             hi_pending;        // INT4: the high nibble goes in next cycle
    reg [3:0]       hi_nib;

    wire use_int4 = (INT4_EN == 1) && int4_mode;

    // the two nibbles, each sign-extended to 8 bits
    wire [7:0] lo8 = {{4{data[3]}}, data[3:0]};
    wire [7:0] hi8 = {{4{hi_nib[3]}}, hi_nib};
    wire _unused = &{lo8, hi8, 1'b0};    // with WBITS = 4 only the low nibbles are stored

    // check the byte before using it
    wire [PW-1:0] base = start ? W_ZERO : count;
    wire [PW-1:0] next = use_int4 ? (base + W_TWO) : (base + W_ONE);
    wire bad = ((WBITS == 4) && !use_int4)     // a 4-bit store cannot hold INT8 weights
            || (next > W_FULL)                 // too many weights
            || (last && (next != W_FULL));     // last byte does not complete the set
    wire take = load_w && !bad;
    assign err = load_w && bad;

    // what enters the tail this cycle
    reg             shift_en;
    reg [WBITS-1:0] tail_in;
    always @(*) begin
        shift_en = 1'b0;
        tail_in  = chain[0];
        if (take) begin
            shift_en = 1'b1;
            tail_in  = use_int4 ? lo8[WBITS-1:0] : data[WBITS-1:0];
        end else if (hi_pending) begin
            shift_en = 1'b1;
            tail_in  = hi8[WBITS-1:0];
        end else if (rotate) begin
            shift_en = 1'b1;
            tail_in  = chain[0];
        end
    end

    // the chain itself (no reset: plain flip-flops are smaller)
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
            count      <= W_ZERO;
            hi_pending <= 1'b0;
            hi_nib     <= 4'd0;
        end else begin
            hi_pending <= take && use_int4;
            if (take) begin
                count  <= next;
                hi_nib <= data[7:4];
            end
            if (invalidate)
                count <= W_ZERO;
        end
    end

    assign full = (count == W_FULL);

    // head weight, sign-extended to 8 bits
    generate
        if (WBITS == 8) begin : full_width
            assign w_head = chain[0];
        end else begin : nibble
            assign w_head = {{4{chain[0][3]}}, chain[0]};
        end
    endgenerate

endmodule