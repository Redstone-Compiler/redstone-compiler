module add_bytes(a,b,sum);
  input [7:0] a,b;
  output [8:0] sum;
  assign sum = {1'b0,a} + {1'b0,b};
endmodule
