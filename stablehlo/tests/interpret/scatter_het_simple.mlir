
func.func @scatter_test() -> tensor<4x3xbf16> {
  %operand = stablehlo.constant dense<
  [[0.0, 0.0, 0.0],
   [0.0, 0.0, 0.0],
   [0.0, 0.0, 0.0],
   [0.0, 0.0, 0.0]]
  > : tensor<4x3xbf16>

  %indices = stablehlo.constant dense<
  [[0, 0],
   [2, 1]]
  > : tensor<2x2xi64>

  %updates = stablehlo.constant dense<
  [[5., 6.],
   [7., 8.]]
  > : tensor<2x2xbf16>
  
  %0 = "stablehlo.scatter"(
        %operand,        
        %indices,        
        %updates
      ) <{
        scatter_dimension_numbers = #stablehlo.scatter<
          update_window_dims = [1],
          inserted_window_dims = [0],
          scatter_dims_to_operand_dims = [0, 1],
          index_vector_dim = 1
        >
      }> ({
        ^bb0(%arg68: tensor<bf16>, %arg69: tensor<bf16>):
          "stablehlo.return"(%arg69) : (tensor<bf16>) -> ()
      }) : (
        tensor<4x3xbf16>,      // operand
        tensor<2x2xi64>,     // indices
        tensor<2x2xbf16>       // updates
      ) -> tensor<4x3xbf16>
  return %0 : tensor<4x3xbf16>
}