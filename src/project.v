/*
 * Copyright (c) 2026 Fadil Elbshari
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

// Activation-Sparse Tiny MLP: top level.

module tt_um_fadil_sparse_mlp (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);

    // ---------------- design parameters ----------------
    localparam N_NEUR    = 4;    // neurons: 2 or 4
    localparam N_IN      = 8;    // inputs per neuron: 8 or 16
    localparam ACCW      = 20;   // accumulator width: 16 or 20
    localparam WBITS     = 8;    // stored weight width: 8, or 4 (INT4 only)
    localparam ZERO_SKIP = 1;    // 0 = baseline: no skip gating
    localparam INT4_EN   = 1;    // 0 = baseline: INT8 only

    // ---------------- wires between the modules ----------------
    // mlp_io -> others
    wire [7:0]                data;
    wire                      load_w, load_x, start, last;
    wire                      int4_mode, zero_skip_en;
    wire [3:0]                shift;
    wire                      run, clear, write_cmd, read_cmd, io_err;

    // mlp_buffers -> others
    wire [7:0]                x;
    wire [N_NEUR*8-1:0]       w_col;
    wire                      buf_err;

    // mlp_ctrl -> others
    wire [$clog2(N_IN)-1:0]   idx;
    wire                      mac_clear, step, finish;
    wire                      busy, done, error;

    // mlp_macbank -> others
    wire [N_NEUR*8-1:0]       y;
    wire [$clog2(N_IN+1)-1:0] skip_cnt;
    wire                      saturated, mac_done;

    // ---------------- the four modules ----------------
    mlp_io #(
        .N_NEUR (N_NEUR),
        .N_IN   (N_IN),
        .INT4_EN(INT4_EN)
    ) io (
        .clk         (clk),
        .rst_n       (rst_n),
        .ui_in       (ui_in),
        .uio_in      (uio_in),
        .uo_out      (uo_out),
        .uio_out     (uio_out),
        .uio_oe      (uio_oe),
        .data        (data),
        .load_w      (load_w),
        .load_x      (load_x),
        .start       (start),
        .last        (last),
        .int4_mode   (int4_mode),
        .zero_skip_en(zero_skip_en),
        .shift       (shift),
        .run         (run),
        .clear       (clear),
        .write_cmd   (write_cmd),
        .read_cmd    (read_cmd),
        .err         (io_err),
        .busy        (busy),
        .done        (done),
        .error       (error),
        .saturated   (saturated),
        .y           (y),
        .skip_cnt    (skip_cnt)
    );

    mlp_buffers #(
        .N_NEUR (N_NEUR),
        .N_IN   (N_IN),
        .INT4_EN(INT4_EN),
        .WBITS  (WBITS)
    ) buffers (
        .clk      (clk),
        .rst_n    (rst_n),
        .data     (data),
        .load_w   (load_w),
        .load_x   (load_x),
        .start    (start),
        .last     (last),
        .int4_mode(int4_mode),
        .idx      (idx),
        .x_out    (x),
        .w_col    (w_col),
        .err      (buf_err)
    );

    mlp_ctrl #(
        .N_IN(N_IN)
    ) ctrl (
        .clk      (clk),
        .rst_n    (rst_n),
        .run      (run),
        .clear    (clear),
        .write_cmd(write_cmd),
        .read_cmd (read_cmd),
        .ext_err  (io_err || buf_err),
        .mac_done (mac_done),
        .idx      (idx),
        .mac_clear(mac_clear),
        .step     (step),
        .finish   (finish),
        .busy     (busy),
        .done     (done),
        .error    (error)
    );

    mlp_macbank #(
        .N_NEUR   (N_NEUR),
        .N_IN     (N_IN),
        .ACCW     (ACCW),
        .ZERO_SKIP(ZERO_SKIP)
    ) macbank (
        .clk         (clk),
        .rst_n       (rst_n),
        .clear       (mac_clear),
        .step        (step),
        .finish      (finish),
        .zero_skip_en(zero_skip_en),
        .shift       (shift),
        .x           (x),
        .w_col       (w_col),
        .y           (y),
        .skip_cnt    (skip_cnt),
        .saturated   (saturated),
        .done        (mac_done)
    );

    // List all unused inputs to prevent warnings
    wire _unused = &{ena, 1'b0};

endmodule