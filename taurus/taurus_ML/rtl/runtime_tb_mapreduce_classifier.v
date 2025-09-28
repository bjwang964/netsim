`timescale 1ns/1ps

`include "model_params.vh"

module runtime_tb_mapreduce_classifier;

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

    integer input_fd;
    integer output_fd;
    integer status;
    integer line_num;
    integer break_loop;
    integer feats [0:NUM_FEATURES-1];

    reg [1023:0] input_path;
    reg [1023:0] output_path;

    initial begin : main
        input_path = "rtl/runtime_vectors.txt";
        output_path = "rtl/runtime_results.txt";
        if ($value$plusargs("INPUT_FILE=%s", input_path)) begin
            $display("Using input file: %0s", input_path);
        end
        if ($value$plusargs("OUTPUT_FILE=%s", output_path)) begin
            $display("Using output file: %0s", output_path);
        end

        input_fd = $fopen(input_path, "r");
        if (input_fd == 0) begin
            $display("ERROR: cannot open input vector file %0s", input_path);
            $finish;
        end
        output_fd = $fopen(output_path, "w");
        if (output_fd == 0) begin
            $display("ERROR: cannot open output result file %0s", output_path);
            $finish;
        end

        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        line_num = 0;
        break_loop = 0;
        while (!break_loop && !$feof(input_fd)) begin
            status = $fscanf(input_fd,
                "%d %d %d %d %d %d %d %d %d\n",
                feats[0], feats[1], feats[2], feats[3], feats[4], feats[5], feats[6], feats[7], feats[8]
            );
            if (status == -1) begin
                break_loop = 1;
            end else if (status == 0) begin
                @(posedge clk);
            end else if (status != NUM_FEATURES) begin
                $display("WARNING: malformed vector line %0d (status=%0d)", line_num + 1, status);
                @(posedge clk);
            end else begin
                line_num = line_num + 1;
                features_flat[DATA_WIDTH-1:0] = feats[0];
                features_flat[2*DATA_WIDTH-1:DATA_WIDTH] = feats[1];
                features_flat[3*DATA_WIDTH-1:2*DATA_WIDTH] = feats[2];
                features_flat[4*DATA_WIDTH-1:3*DATA_WIDTH] = feats[3];
                features_flat[5*DATA_WIDTH-1:4*DATA_WIDTH] = feats[4];
                features_flat[6*DATA_WIDTH-1:5*DATA_WIDTH] = feats[5];
                features_flat[7*DATA_WIDTH-1:6*DATA_WIDTH] = feats[6];
                features_flat[8*DATA_WIDTH-1:7*DATA_WIDTH] = feats[7];
                features_flat[9*DATA_WIDTH-1:8*DATA_WIDTH] = feats[8];
                start = 1'b1;
                @(posedge clk);
                start = 1'b0;
                wait (done == 1'b1);
                @(posedge clk);
                $fwrite(output_fd, "%0d\n", class_id);
            end
        end

        $fclose(input_fd);
        $fclose(output_fd);
        $finish;
    end
endmodule
