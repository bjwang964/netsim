`timescale 1ns/1ps

`include "model_params.vh"

module mapreduce_pe #(
    parameter integer IN0_WIDTH = ACC_WIDTH,
    parameter integer IN1_WIDTH = ACC_WIDTH,
    parameter integer OUT_WIDTH = ACC_WIDTH
)(
    input  wire clk,
    input  wire rst_n,
    input  wire en,
    input  wire mode,
    input  wire signed [IN0_WIDTH-1:0] in0,
    input  wire signed [IN1_WIDTH-1:0] in1,
    output reg  signed [OUT_WIDTH-1:0] out,
    output reg  valid
);

    wire signed [OUT_WIDTH-1:0] in0_ext;
    wire signed [OUT_WIDTH-1:0] in1_ext;
    assign in0_ext = {{(OUT_WIDTH-IN0_WIDTH){in0[IN0_WIDTH-1]}}, in0};
    assign in1_ext = {{(OUT_WIDTH-IN1_WIDTH){in1[IN1_WIDTH-1]}}, in1};

    wire signed [IN0_WIDTH+IN1_WIDTH-1:0] product;
    wire signed [OUT_WIDTH-1:0] product_trunc;
    wire signed [OUT_WIDTH-1:0] sum_value;
    wire signed [OUT_WIDTH-1:0] comb_result;

    assign product = $signed(in0) * $signed(in1);
    assign product_trunc = product[OUT_WIDTH-1:0];
    assign sum_value = in0_ext + in1_ext;
    assign comb_result = mode ? sum_value : product_trunc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out   <= '0;
            valid <= 1'b0;
        end else begin
            if (en) begin
                out   <= comb_result;
                valid <= 1'b1;
            end else begin
                valid <= 1'b0;
            end
        end
    end

endmodule

module mapreduce_classifier (
    input wire clk,
    input wire rst_n,
    input wire start,
    input wire [NUM_FEATURES*DATA_WIDTH-1:0] features_flat,
    output reg done,
    output reg [1:0] class_id,
    output reg signed [ACC_WIDTH-1:0] score0,
    output reg signed [ACC_WIDTH-1:0] score1,
    output reg signed [ACC_WIDTH-1:0] score2
);

    localparam PE_MODE_MUL = 1'b0;
    localparam PE_MODE_ADD = 1'b1;

    wire signed [DATA_WIDTH-1:0] features   [0:NUM_FEATURES-1];

    genvar fi;
    generate
        for (fi = 0; fi < NUM_FEATURES; fi = fi + 1) begin : feature_unpack
            assign features[fi] = features_flat[(fi+1)*DATA_WIDTH-1 -: DATA_WIDTH];
        end
    endgenerate

    genvar ci;
    genvar cj;

    integer c;
    integer f;

    reg busy;

    reg signed [ACC_WIDTH-1:0] score_reg [0:NUM_CLASSES-1][0:NUM_FEATURES];
    reg score_reg_valid [0:NUM_CLASSES-1][0:NUM_FEATURES];
    reg signed [ACC_WIDTH-1:0] score_hold [0:NUM_CLASSES-1][0:NUM_FEATURES-1];
    reg score_hold_valid [0:NUM_CLASSES-1][0:NUM_FEATURES-1];

    wire signed [ACC_WIDTH-1:0] mul_out [0:NUM_CLASSES-1][0:NUM_FEATURES-1];
    wire mul_valid [0:NUM_CLASSES-1][0:NUM_FEATURES-1];
    wire signed [ACC_WIDTH-1:0] add_out [0:NUM_CLASSES-1][0:NUM_FEATURES-1];
    wire add_valid [0:NUM_CLASSES-1][0:NUM_FEATURES-1];

    reg [NUM_CLASSES-1:0] final_valid;
    reg [1:0] next_best;
    reg signed [ACC_WIDTH-1:0] next_max;
    reg signed [WEIGHT_WIDTH-1:0] bias_tmp;

    function automatic signed [WEIGHT_WIDTH-1:0] weight_value;
        input integer class_idx;
        input integer feat_idx;
        begin
            weight_value = '0;
            if (class_idx == 0) begin
                case (feat_idx)
                    0: weight_value = W_0_0;
                    1: weight_value = W_0_1;
                    2: weight_value = W_0_2;
                    3: weight_value = W_0_3;
                    4: weight_value = W_0_4;
                    5: weight_value = W_0_5;
                    6: weight_value = W_0_6;
                    7: weight_value = W_0_7;
                    8: weight_value = W_0_8;
                    default: weight_value = '0;
                endcase
            end else if (class_idx == 1) begin
                case (feat_idx)
                    0: weight_value = W_1_0;
                    1: weight_value = W_1_1;
                    2: weight_value = W_1_2;
                    3: weight_value = W_1_3;
                    4: weight_value = W_1_4;
                    5: weight_value = W_1_5;
                    6: weight_value = W_1_6;
                    7: weight_value = W_1_7;
                    8: weight_value = W_1_8;
                    default: weight_value = '0;
                endcase
            end else if (class_idx == 2) begin
                case (feat_idx)
                    0: weight_value = W_2_0;
                    1: weight_value = W_2_1;
                    2: weight_value = W_2_2;
                    3: weight_value = W_2_3;
                    4: weight_value = W_2_4;
                    5: weight_value = W_2_5;
                    6: weight_value = W_2_6;
                    7: weight_value = W_2_7;
                    8: weight_value = W_2_8;
                    default: weight_value = '0;
                endcase
            end else begin
                weight_value = '0;
            end
        end
    endfunction

    function automatic signed [WEIGHT_WIDTH-1:0] bias_value;
        input integer class_idx;
        begin
            case (class_idx)
                0: bias_value = B_0;
                1: bias_value = B_1;
                2: bias_value = B_2;
                default: bias_value = '0;
            endcase
        end
    endfunction

    generate
        for (ci = 0; ci < NUM_CLASSES; ci = ci + 1) begin : gen_class
            for (cj = 0; cj < NUM_FEATURES; cj = cj + 1) begin : gen_feature
                mapreduce_pe #(
                    .IN0_WIDTH(WEIGHT_WIDTH),
                    .IN1_WIDTH(DATA_WIDTH),
                    .OUT_WIDTH(ACC_WIDTH)
                ) pe_mul (
                    .clk(clk),
                    .rst_n(rst_n),
                    .en(score_reg_valid[ci][cj]),
                    .mode(PE_MODE_MUL),
                    .in0(weight_value(ci, cj)),
                    .in1(features[cj]),
                    .out(mul_out[ci][cj]),
                    .valid(mul_valid[ci][cj])
                );

                mapreduce_pe #(
                    .IN0_WIDTH(ACC_WIDTH),
                    .IN1_WIDTH(ACC_WIDTH),
                    .OUT_WIDTH(ACC_WIDTH)
                ) pe_add (
                    .clk(clk),
                    .rst_n(rst_n),
                    .en(mul_valid[ci][cj] & score_hold_valid[ci][cj]),
                    .mode(PE_MODE_ADD),
                    .in0(score_hold[ci][cj]),
                    .in1(mul_out[ci][cj]),
                    .out(add_out[ci][cj]),
                    .valid(add_valid[ci][cj])
                );
            end
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            start_q <= 1'b0;
            busy <= 1'b0;
            done <= 1'b0;
            class_id <= 2'd0;
            score0 <= '0;
            score1 <= '0;
            score2 <= '0;
            next_best <= 2'd0;
            next_max <= '0;
            final_valid <= '0;
            for (c = 0; c < NUM_CLASSES; c = c + 1) begin
                for (f = 0; f < NUM_FEATURES; f = f + 1) begin
                    score_reg[c][f] <= '0;
                    score_reg_valid[c][f] <= 1'b0;
                    score_hold[c][f] <= '0;
                    score_hold_valid[c][f] <= 1'b0;
                end
                score_reg[c][NUM_FEATURES] <= '0;
                score_reg_valid[c][NUM_FEATURES] <= 1'b0;
            end
        end else begin
            done <= 1'b0;

            if (start && !busy) begin
                busy <= 1'b1;
                for (c = 0; c < NUM_CLASSES; c = c + 1) begin
                    bias_tmp = bias_value(c);
                    score_reg[c][0] <= {{(ACC_WIDTH-WEIGHT_WIDTH){bias_tmp[WEIGHT_WIDTH-1]}}, bias_tmp};
                    score_reg_valid[c][0] <= 1'b1;
                    score_reg_valid[c][NUM_FEATURES] <= 1'b0;
                    final_valid[c] <= 1'b0;
                    for (f = 0; f < NUM_FEATURES; f = f + 1) begin
                        score_hold_valid[c][f] <= 1'b0;
                        score_reg_valid[c][f+1] <= 1'b0;
                    end
                end
            end

            for (c = 0; c < NUM_CLASSES; c = c + 1) begin
                for (f = 0; f < NUM_FEATURES; f = f + 1) begin
                    if (score_reg_valid[c][f]) begin
                        score_hold[c][f] <= score_reg[c][f];
                        score_hold_valid[c][f] <= 1'b1;
                        score_reg_valid[c][f] <= 1'b0;
                    end

                    if (add_valid[c][f]) begin
                        score_reg[c][f+1] <= add_out[c][f];
                        score_reg_valid[c][f+1] <= 1'b1;
                        score_hold_valid[c][f] <= 1'b0;
                        if (f == NUM_FEATURES-1) begin
                            final_valid[c] <= 1'b1;
                        end
                    end
                end
            end

            if (busy && (&final_valid)) begin
                next_best = 2'd0;
                next_max  = score_reg[0][NUM_FEATURES];
                if (score_reg[1][NUM_FEATURES] > next_max) begin
                    next_best = 2'd1;
                    next_max  = score_reg[1][NUM_FEATURES];
                end
                if (score_reg[2][NUM_FEATURES] > next_max) begin
                    next_best = 2'd2;
                    next_max  = score_reg[2][NUM_FEATURES];
                end

                class_id <= next_best;
                score0 <= score_reg[0][NUM_FEATURES];
                score1 <= score_reg[1][NUM_FEATURES];
                score2 <= score_reg[2][NUM_FEATURES];
                done <= 1'b1;
                busy <= 1'b0;
                final_valid <= '0;
            end
        end
    end

endmodule
