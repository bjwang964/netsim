`timescale 1ns/1ps

`include "model_params.vh"

module tb_mapreduce_classifier;

    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg [NUM_FEATURES*DATA_WIDTH-1:0] features_flat = {NUM_FEATURES*DATA_WIDTH{1'b0}};
    wire done;
    wire [1:0] class_id;
    wire signed [ACC_WIDTH-1:0] score0;
    wire signed [ACC_WIDTH-1:0] score1;
    wire signed [ACC_WIDTH-1:0] score2;

    mapreduce_classifier dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .features_flat(features_flat),
        .done(done),
        .class_id(class_id),
        .score0(score0),
        .score1(score1),
        .score2(score2)
    );

    always #5 clk = ~clk;

    integer fd;
    integer status;
    integer line_num;
    integer errors;
    integer successes;

    integer v0;
    integer v1;
    integer v2;
    integer v3;
    integer v4;
    integer v5;
    integer v6;
    integer v7;
    integer v8;
    integer label;

    initial begin
        $dumpfile("mapreduce_tb.vcd");
        $dumpvars(0, tb_mapreduce_classifier);

        errors = 0;
        successes = 0;
        line_num = 0;

        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        fd = $fopen("rtl/test_vectors.txt", "r");
        if (fd == 0) begin
            $display("ERROR: could not open rtl/test_vectors.txt");
            $finish;
        end

        while (!$feof(fd)) begin
            status = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d\n", v0, v1, v2, v3, v4, v5, v6, v7, v8, label);
            line_num = line_num + 1;
            if (status != 10) begin
                $display("WARNING: Skipping malformed line %0d", line_num);
            end else begin
                features_flat[DATA_WIDTH-1:0] = v0;
                features_flat[2*DATA_WIDTH-1:DATA_WIDTH] = v1;
                features_flat[3*DATA_WIDTH-1:2*DATA_WIDTH] = v2;
                features_flat[4*DATA_WIDTH-1:3*DATA_WIDTH] = v3;
                features_flat[5*DATA_WIDTH-1:4*DATA_WIDTH] = v4;
                features_flat[6*DATA_WIDTH-1:5*DATA_WIDTH] = v5;
                features_flat[7*DATA_WIDTH-1:6*DATA_WIDTH] = v6;
                features_flat[8*DATA_WIDTH-1:7*DATA_WIDTH] = v7;
                features_flat[9*DATA_WIDTH-1:8*DATA_WIDTH] = v8;

                start = 1'b1;
                @(posedge clk);
                start = 1'b0;
                wait (done == 1'b1);
                @(posedge clk);

                $display(
                    "Vector %0d: features=%0d %0d %0d %0d %0d %0d %0d %0d %0d | expected=%0d predicted=%0d | scores=%0d %0d %0d",
                    line_num,
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                    v8,
                    label,
                    class_id,
                    score0,
                    score1,
                    score2
                );

                if (class_id === label[1:0]) begin
                    successes = successes + 1;
                end else begin
                    errors = errors + 1;
                    $display(
                        "Mismatch on line %0d: expected %0d got %0d (scores: %0d %0d %0d) features: %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                        line_num,
                        label,
                        class_id,
                        score0,
                        score1,
                        score2,
                        $signed(dut.features[0]),
                        $signed(dut.features[1]),
                        $signed(dut.features[2]),
                        $signed(dut.features[3]),
                        $signed(dut.features[4]),
                        $signed(dut.features[5]),
                        $signed(dut.features[6]),
                        $signed(dut.features[7]),
                        $signed(dut.features[8])
                    );
                end
            end
        end

        $fclose(fd);
        $display("Simulation complete. Pass=%0d Fail=%0d", successes, errors);
        if (errors == 0) begin
            $display("All hardware test vectors classified correctly.");
        end else begin
            $display("Hardware classification mismatches detected.");
        end
        $finish;
    end
endmodule
