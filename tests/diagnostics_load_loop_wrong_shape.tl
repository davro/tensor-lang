// ============================================================================
// TensorLang diagnostics: a file of the wrong shape in the middle of a loop
// ============================================================================
// The shape is declared (2, 2). The file of iteration 0 has it; the file of iteration 1 is (2, 3).
// @EXPECT_FAILURE: [E-LOAD-LOOP]
// @EXPECT_FAILURE: step = 1
// @EXPECT_FAILURE: (2, 3)
let acc: Tensor[f32, (2, 2)] = fill(0.0, (2, 2))

for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("tests/diagnostics_load_loop_shape_{step}.npy")
    let acc_new = add(acc, x)
    acc = acc_new
}
