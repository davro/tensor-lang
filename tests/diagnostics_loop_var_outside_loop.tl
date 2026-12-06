// ============================================================================
// TensorLang diagnostics: a loop variable used in a load() outside its loop
// ============================================================================
// @EXPECT_FAILURE: [E-LOOP-VAR]
// @EXPECT_FAILURE: {step}
// @EXPECT_FAILURE: only available inside that loop's body
let acc: Tensor[f32, (2, 2)] = fill(0.0, (2, 2))

for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("tests/for_loop_load_indexed_{step}.npy")
    let acc_new = add(acc, x)
    acc = acc_new
}

let after: Tensor[f32, (2, 2)] = load("tests/for_loop_load_indexed_{step}.npy")
