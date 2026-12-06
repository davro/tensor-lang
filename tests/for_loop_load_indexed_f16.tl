// ============================================================================
// TensorLang: indexed load() in an f16 loop
// ============================================================================
// Two f16 batches, [[1.5,2.5],[3.5,4.5]] and [[10,20],[30,40]], summed: [[11.5,22.5],[33.5,44.5]].
// All four sums are exact in f16. Expected value derived by hand.
//
// @EXPECTED
// {"result": [[11.5, 22.5], [33.5, 44.5]]}
let acc: Tensor[f16, (2, 2)] = [[0.0, 0.0], [0.0, 0.0]]

for step in range(2) {
    let x: Tensor[f16, (2, 2)] = load("tests/for_loop_load_indexed_f16_{step}.npy")
    let acc_new = add(acc, x)
    acc = acc_new
}

let result = acc
