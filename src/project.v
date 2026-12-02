/*
 * Copyright (c) 2026 Fadil Elbshari
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

// Activation-Sparse Tiny MLP: top level.
// No logic here: it only connects the four modules and sets the parameters.
// Change the localparams below for the sweep and the baseline.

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
    localparam N_NEUR    = 2;    // neurons: 2 or 4
    localparam N_IN      = 8;    // features per inference: 8 or 16
    localparam ACCW      = 16;   // accumulator width: 16 or 20
    localparam WBITS     = 8;    // stored weight width: 8, or 4 (INT4 only)
    localparam ZERO_SKIP = 1;    // 0 = baseline: no skip gating
    localparam INT4_EN   = 1;    // 0 = baseline: INT8 only

    // ---------------- wires between the modules ----------------
    // mlp_io -> others
    wire [7:0]                data;
    wire                      start, last;
    wire                      load_w, load_x, run, clear, write_cmd, read_cmd, io_err;
    wire                      int4_mode, zero_skip_en;
    wire [3:0]                shift;
    wire [$clog2(N_NEUR)-1:0] rd_sel;

    // mlp_buffers -> others
    wire [7:0]                w_head;
    wire                      w_full, buf_err;

    // mlp_ctrl -> others
    wire                      rotate, invalidate;
    wire                      mac_clear, take_x, prod_start, bit_step, bit_last, acc_add, skip_inc;
    wire [$clog2(N_NEUR)-1:0] n;
    wire                      busy, ready, done, error;

    // mlp_macbank -> others
    wire [7:0]                y_byte;
    wire [$clog2(N_IN+1)-1:0] skip_cnt;
    wire                      saturated;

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
        .start       (start),
        .last        (last),
        .load_w      (load_w),
        .load_x      (load_x),
        .run         (run),
        .clear       (clear),
        .write_cmd   (write_cmd),
        .read_cmd    (read_cmd),
        .err         (io_err),
        .int4_mode   (int4_mode),
        .zero_skip_en(zero_skip_en),
        .shift       (shift),
        .rd_sel      (rd_sel),
        .y_byte      (y_byte),
        .skip_cnt    (skip_cnt),
        .busy        (busy),
        .ready       (ready),
        .done        (done),
        .error       (error),
        .saturated   (saturated)
    );

    mlp_buffers #(
        .N_NEUR (N_NEUR),
        .N_IN   (N_IN),
        .INT4_EN(INT4_EN),
        .WBITS  (WBITS)
    ) buffers (
        .clk       (clk),
        .rst_n     (rst_n),
        .data      (data),
        .load_w    (load_w),
        .start     (start),
        .last      (last),
        .int4_mode (int4_mode),
        .rotate    (rotate),
        .invalidate(invalidate),
        .w_head    (w_head),
        .full      (w_full),
        .err       (buf_err)
    );

    mlp_ctrl #(
        .N_NEUR   (N_NEUR),
        .N_IN     (N_IN),
        .ZERO_SKIP(ZERO_SKIP)
    ) ctrl (
        .clk         (clk),
        .rst_n       (rst_n),
        .run         (run),
        .clear       (clear),
        .write_cmd   (write_cmd),
        .load_x      (load_x),
        .read_cmd    (read_cmd),
        .ext_err     (io_err || buf_err),
        .last        (last),
        .x_zero      (data == 8'd0),
        .zero_skip_en(zero_skip_en),
        .int4_mode   (int4_mode),
        .w_full      (w_full),
        .rotate      (rotate),
        .invalidate  (invalidate),
        .mac_clear   (mac_clear),
        .take_x      (take_x),
        .prod_start  (prod_start),
        .bit_step    (bit_step),
        .bit_last    (bit_last),
        .acc_add     (acc_add),
        .skip_inc    (skip_inc),
        .n           (n),
        .busy        (busy),
        .ready       (ready),
        .done        (done),
        .error       (error)
    );

    mlp_macbank #(
        .N_NEUR(N_NEUR),
        .N_IN  (N_IN),
        .ACCW  (ACCW)
    ) macbank (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (mac_clear),
        .take_x    (take_x),
        .prod_start(prod_start),
        .bit_step  (bit_step),
        .bit_last  (bit_last),
        .acc_add   (acc_add),
        .skip_inc  (skip_inc),
        .n_sel     (n),
        .int4_mode (int4_mode),
        .x_in      (data),
        .w_in      (w_head),
        .shift     (shift),
        .rd_sel    (rd_sel),
        .y_byte    (y_byte),
        .skip_cnt  (skip_cnt),
        .saturated (saturated)
    );

    // List all unused inputs to prevent warnings
    wire _unused = &{ena, 1'b0};

endmodule