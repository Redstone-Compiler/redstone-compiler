module slots(put_a, put_b, bus, first, second);
  input put_a, put_b;
  input [7:0] bus;
  output reg [7:0] first, second;

  always @(*) begin
    if (put_a) begin first <= bus; end
  end
  always @(*) begin
    if (put_b) begin second <= bus; end
  end
endmodule
