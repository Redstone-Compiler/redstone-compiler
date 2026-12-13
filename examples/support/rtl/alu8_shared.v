// Equivalent to test/alu_display/alu8.v with one shared carry chain.
// The example checks both implementations against the arithmetic oracle.
module alu8(a, b, op, y, z, n, c, v);
  input [7:0] a, b;
  input [2:0] op;
  output [7:0] y;
  output z, n, c, v;
  wire sub;
  wire [7:0] result;
  wire carry;
  assign sub = op == 3'd1;
  add_sub arithmetic(.a(a), .b(b), .subtract(sub), .y(result), .c(carry));
  assign y = op == 3'd0 ? result :
             op == 3'd1 ? result :
             op == 3'd2 ? a & b :
             op == 3'd3 ? a | b :
             op == 3'd4 ? a ^ b :
             op == 3'd5 ? a :
             op == 3'd6 ? {a[6:0], 1'b0} : {1'b0, a[7:1]};
  assign z = y == 8'd0;
  assign n = y[7];
  assign c = op == 3'd0 ? carry :
             op == 3'd1 ? carry :
             op == 3'd6 ? a[7] :
             op == 3'd7 ? a[0] : 1'b0;
  assign v = op == 3'd0 ? (~(a[7] ^ b[7]) & (y[7] ^ a[7])) :
             op == 3'd1 ? ((a[7] ^ b[7]) & (y[7] ^ a[7])) : 1'b0;
endmodule
