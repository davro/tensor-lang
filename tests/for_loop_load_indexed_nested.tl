// ============================================================================
// TensorLang: indexed load() with two loop variables
// ============================================================================
// Six files, one per (step, k): the file for step s and k holds 10*s + k + 1, so the values are
// 1, 2, 11, 12, 21, 22 and their sum is 69. The outer loop is longer than the inner one, so
// reading `{k}_{step}` by mistake would ask for a file that does not exist.
//
// @EXPECTED
// {"acc": [[69.0]]}
let acc: Tensor[f32, (1, 1)] = [[0.0]]

for step in range(3) {
    for k in range(2) {
        let x: Tensor[f32, (1, 1)] = load("tests/for_loop_load_indexed_nested_{step}_{k}.npy")
        let acc_new = add(acc, x)
        acc = acc_new
    }
}
