func.func @scatter_test() -> tensor<13x4xbf16> {

  %cst_7 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  %1 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<bf16>) -> tensor<13x32xbf16>
  
  %238 = stablehlo.iota dim = 0 : tensor<13xi64>
  %239 = stablehlo.broadcast_in_dim %238, dims = [0] : (tensor<13xi64>) -> tensor<13x4x1xi64>
  
  %242 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<32xbf16>) -> tensor<13x32xbf16>
  %243 = stablehlo.add %241, %242 : tensor<13x32xbf16>
  %244 = stablehlo.iota dim = 0 : tensor<32xi32>
  %245 = stablehlo.broadcast_in_dim %244, dims = [1] : (tensor<32xi32>) -> tensor<13x32xi32>
  %246:2 = "stablehlo.sort"(%243, %245) <{dimension = 1 : i64}> ({
      ^bb0(%arg62: tensor<bf16>, %arg63: tensor<bf16>, %arg64: tensor<i32>, %arg65: tensor<i32>):
      %286 = stablehlo.compare  GT, %arg62, %arg63,  TOTALORDER : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
      stablehlo.return %286 : tensor<i1>
      }) : (tensor<13x32xbf16>, tensor<13x32xi32>) -> (tensor<13x32xbf16>, tensor<13x32xi32>)

  %247 = stablehlo.slice %246#1 [0:13, 0:4] : (tensor<13x32xi32>) -> tensor<13x4xi32>
  %248 = stablehlo.convert %247 : (tensor<13x4xi32>) -> tensor<13x4xi64>
  %249 = stablehlo.reshape %248 : (tensor<13x4xi64>) -> tensor<13x4x1xi64>
  
  %250 = stablehlo.concatenate %239, %249, dim = 2 : (tensor<13x4x1xi64>, tensor<13x4x1xi64>) -> tensor<13x4x2xi64>

  
  
  %0 = "stablehlo.scatter"(
        %operand,        
        %indices,        
        %updates
      ) <{
        scatter_dimension_numbers = #stablehlo.scatter<
          inserted_window_dims = [0, 1],
          scatter_dims_to_operand_dims = [0, 1],
          index_vector_dim = 2
        >
      }> ({
        ^bb0(%arg68: tensor<bf16>, %arg69: tensor<bf16>):
          "stablehlo.return"(%arg69) : (tensor<bf16>) -> ()
      }) : (
        tensor<13x4xbf16>,      // operand
        tensor<13x4x2xi64>,     // indices
        tensor<13x4xbf16>       // updates
      ) -> tensor<13x4xbf16>
  return %0 : tensor<13x4xbf16>
}