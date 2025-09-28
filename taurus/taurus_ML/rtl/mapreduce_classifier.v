`timescale 1ns/1ps

`include "model_params.vh"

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

    wire signed [DATA_WIDTH-1:0] features   [0:NUM_FEATURES-1];

    genvar fi;
    generate
        for (fi = 0; fi < NUM_FEATURES; fi = fi + 1) begin : feature_unpack
            assign features[fi] = features_flat[(fi+1)*DATA_WIDTH-1 -: DATA_WIDTH];
        end
    endgenerate

    genvar ci;
    reg start_d;
    reg signed [ACC_WIDTH-1:0] score_next [0:NUM_CLASSES-1];
    reg [1:0] class_next;
 
    integer c;
    integer f;
    reg signed [ACC_WIDTH-1:0] w_ext;
    reg signed [ACC_WIDTH-1:0] x_ext;
    reg signed [(2*ACC_WIDTH)-1:0] mult;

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

    always @* begin : mapreduce_compute
        for (c = 0; c < NUM_CLASSES; c = c + 1) begin
            score_next[c] = $signed(bias_value(c));
            for (f = 0; f < NUM_FEATURES; f = f + 1) begin
                w_ext = weight_value(c, f);
                x_ext = features[f];
                mult = w_ext * x_ext;
                score_next[c] = score_next[c] + mult[ACC_WIDTH-1:0];
            end
        end

        class_next = 0;
        for (c = 1; c < NUM_CLASSES; c = c + 1) begin
            if (score_next[c] > score_next[class_next]) begin
                class_next = c[1:0];
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            start_d <= 1'b0;
            done <= 1'b0;
            class_id <= 2'd0;
            score0 <= '0;
            score1 <= '0;
            score2 <= '0;
        end else begin
            start_d <= start;
            done <= 1'b0;
            if (start_d) begin
                class_id <= class_next;
                score0 <= score_next[0];
                score1 <= score_next[1];
                score2 <= score_next[2];
                done <= 1'b1;
            end
        end
    end

endmodule
