`timescale 1ns/1ps

`include "model_params.vh"

module tb_mapreduce_classifier_pipeline;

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
    integer wait_cycles;
    integer stop_loop;

    localparam integer MAX_WAIT_CYCLES = 512;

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

    always @(posedge clk) begin
        if ($time <= 200000) begin
            $display("[monitor %0t] start=%0b start_q=%0b start_edge=%0b busy=%0b done=%0b final_valid=%b", $time, start, dut.start_q, dut.start_edge, dut.busy, done, dut.final_valid);
        end
    end

    initial begin
        $dumpfile("mapreduce_pipeline_tb.vcd");
        $dumpvars(0, tb_mapreduce_classifier_pipeline);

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

    stop_loop = 0;
    while (!$feof(fd) && !stop_loop) begin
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

                $display("[%0t] Starting classification for vector %0d", $time, line_num);
                start = 1'b1;
                @(posedge clk);
                @(posedge clk);
                start = 1'b0;
                wait_cycles = 0;
                while (done !== 1'b1 && wait_cycles < MAX_WAIT_CYCLES) begin
                    @(posedge clk);
                    wait_cycles = wait_cycles + 1;
                    if ((wait_cycles % 32) == 0) begin
                        $display("    wait=%0d done=%0b busy=%0b final_valid=%b", wait_cycles, done, dut.busy, dut.final_valid);
                    end
                end

                if (done !== 1'b1) begin
                    errors = errors + 1;
                    $display("ERROR: Timeout waiting for done on line %0d after %0d cycles", line_num, wait_cycles);
                    $display("    debug busy=%0b final_valid=%b start=%0b start_q=%0b start_edge=%0b",
                        dut.busy,
                        dut.final_valid,
                        start,
                        dut.start_q,
                        dut.start_edge
                    );
                    stop_loop = 1;
                end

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
                        "Mismatch on line %0d: expected %0d got %0d (scores: %0d %0d %0d)",
                        line_num,
                        label,
                        class_id,
                        score0,
                        score1,
                        score2
                    );
                end
            end
        end

        $fclose(fd);
        $display("Pipeline simulation complete. Pass=%0d Fail=%0d", successes, errors);
        if (errors == 0) begin
            $display("All pipeline vectors classified correctly.");
        end else begin
            $display("Pipeline classification mismatches detected.");
        end
        $finish;
    end
endmodule
