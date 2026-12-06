// ============================================================================
// TensorLang diagnostics: a loop that runs one more iteration than there are files
// ============================================================================
// Files 0, 1 and 2 exist; iteration 3 asks for the fourth. The error names the path and the iteration.
// @EXPECT_FAILURE: [E-LOAD-LOOP]
// @EXPECT_FAILURE: for_loop_load_indexed_3.npy
// @EXPECT_FAILURE: step = 3
let acc: Tensor[f32, (2, 2)] = fill(0.0, (2, 2))

for step in range(4) {
    let x: Tensor[f32, (2, 2)] = load("tests/for_loop_load_indexed_{step}.npy")
    let acc_new = add(acc, x)
    acc = acc_new
}
