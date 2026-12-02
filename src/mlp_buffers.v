`default_nettype none

module mlp_buffers 
    #(
        parameter N_NEUR  = 4,
        parameter N_IN    = 8,
        parameter INT4_EN = 1,   // 0 = baseline: INT8 loads only
        parameter WBITS   = 8    // stored weight width: 8, or 4 (then only INT4 loads are allowed)
    )(
        input  wire [7:0] data, // the byte that arrived
        input  wire load_w,     // 1-cycle pulse: data is a weight byte
        input  wire load_x,     // 1-cycle pulse: data is a feature byte

        input  wire clk,
        input  wire rst_n,


        input  wire start,
        input  wire last, 
        input  wire int4_mode,
        input  wire [2:0] idx,
        
        output wire [7:0] x_out,            // x[idx]
        output wire [N_NEUR*8-1:0] w_col,   // w[n][idx] for every neuron, neuron 0 in [7:0]
        output reg err                      // 1-cycle pulse: bad load
    );

    localparam N_W = N_NEUR * N_IN;              // number of weights
    localparam PW  = $clog2(N_W + 1);            // weight pointer width (counts 0..N_W)
    localparam PX  = $clog2(N_IN + 1);           // feature pointer width (counts 0..N_IN)
    localparam AW  = $clog2(N_W);                // weight address width
    localparam AX  = $clog2(N_IN);               // feature address width

    localparam [PW-1:0] W_ZERO = 0;
    localparam [PW-1:0] W_ONE  = 1;
    localparam [PW-1:0] W_TWO  = 2;
    localparam [PW-1:0] W_FULL = N_W;
    localparam [PX-1:0] X_ZERO = 0;
    localparam [PX-1:0] X_ONE  = 1;
    localparam [PX-1:0] X_FULL = N_IN;

    reg [WBITS-1:0] wmem [0:N_W-1];
    reg [7:0] xmem [0:N_IN-1];
    reg [PW-1:0] w_ptr;            // where the next weight goes
    reg [PX-1:0] x_ptr;            // where the next feature goes

    wire use_int4 = (INT4_EN == 1) && int4_mode;

    // the two nibbles of the byte, each sign-extended to 8 bits
    wire [7:0] lo8 = {{4{data[3]}}, data[3:0]};
    wire [7:0] hi8 = {{4{data[7]}}, data[7:4]};

    // weight byte: where it starts, where the pointer ends up, and whether it is bad
    wire [PW-1:0] w_base = start ? W_ZERO : w_ptr;
    wire [PW-1:0] w_base1 = w_base + W_ONE;     // second weight of an INT4 byte
    wire [PW-1:0] w_next = use_int4 ? (w_base + W_TWO) : w_base1;
    wire w_bad = ((WBITS == 4) && !use_int4)     // a 4-bit store cannot hold INT8 weights
              || (w_next > W_FULL)               // past the end of the buffer
              || (last && (w_next != W_FULL));   // last byte does not fill the buffer

    // feature byte: same idea, always 1 byte = 1 feature
    wire [PX-1:0] x_base = start ? X_ZERO : x_ptr;
    wire [PX-1:0] x_next = x_base + X_ONE;
    wire x_bad = (x_next > X_FULL)
              || (last && (x_next != X_FULL));

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_ptr <= W_ZERO;
            x_ptr <= X_ZERO;
            err   <= 1'b0;
            for (k = 0; k < N_W; k = k + 1)
                wmem[k] <= 0;
            for (k = 0; k < N_IN; k = k + 1)
                xmem[k] <= 8'd0;
        end else begin
            err <= 1'b0;

            if (load_w) begin
                if (w_bad) begin
                    err <= 1'b1;
                end else begin
                    if (use_int4) begin
                        wmem[w_base[AW-1:0]]  <= lo8[WBITS-1:0];
                        wmem[w_base1[AW-1:0]] <= hi8[WBITS-1:0];
                    end else begin
                        wmem[w_base[AW-1:0]] <= data[WBITS-1:0];
                    end
                    w_ptr <= w_next;
                end
            end

            if (load_x) begin
                if (x_bad) begin
                    err <= 1'b1;
                end else begin
                    xmem[x_base[AX-1:0]] <= data;
                    x_ptr <= x_next;
                end
            end
        end
    end

    // read side: pick input idx for the macbank
    assign x_out = xmem[idx];

    genvar n;
    generate
        for (n = 0; n < N_NEUR; n = n + 1) begin : col
            wire [WBITS-1:0] w = wmem[n*N_IN + idx];
            if (WBITS == 8) begin : full
                assign w_col[n*8+7 : n*8] = w;
            end else begin : nibble
                assign w_col[n*8+7 : n*8] = {{4{w[3]}}, w};   // sign-extend 4 -> 8 bits
            end
        end
    endgenerate

endmodule