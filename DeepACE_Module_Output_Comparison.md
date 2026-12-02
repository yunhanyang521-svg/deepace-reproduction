# DeepACE Module Output Comparison

The value columns show the exact scalar output or the mean of all tensor elements. Errors are computed element by element before aggregation.

| Stage | Output | Values | Authors | Reimplementation | Max absolute error | Mean absolute error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Network | LSTM output (eval) | 384 | -0.00897631490291 | -0.00897631490291 | 0.000000000e+00 | 0.000000000e+00 |
| Network | LSTM hidden state (eval) | 96 | -0.0182515079117 | -0.0182515079117 | 0.000000000e+00 | 0.000000000e+00 |
| Network | LSTM cell state (eval) | 96 | -0.0437570989016 | -0.0437570989016 | 0.000000000e+00 | 0.000000000e+00 |
| Network | LSTM output (train) | 384 | -0.0121890756623 | -0.0121890756623 | 0.000000000e+00 | 0.000000000e+00 |
| Network | LSTM hidden state (train) | 96 | -0.0220891444997 | -0.0220891444997 | 0.000000000e+00 | 0.000000000e+00 |
| Network | LSTM cell state (train) | 96 | -0.0619131631732 | -0.0619131631732 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Outcome Head 0 | 6 | -0.222382724285 | -0.222382724285 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Propensity Head 0 | 6 | 0.498563920458 | 0.498563920458 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Outcome Head 1 | 6 | 0.147221246734 | 0.147221246734 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Propensity Head 1 | 6 | 0.467649370432 | 0.467649370432 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Outcome Head 2 | 6 | 0.105690974742 | 0.105690974742 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Propensity Head 2 | 6 | 0.551208426555 | 0.551208426555 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Outcome Head 3 | 6 | 0.0218341350555 | 0.0218341350555 | 0.000000000e+00 | 0.000000000e+00 |
| Network | Propensity Head 3 | 6 | 0.528151502212 | 0.528151502212 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (input) | Parameter initialization | 3082 | -0.00186308433702 | -0.00186308433702 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (input) | Encoder input | 160 | 0.119457602518 | 0.119457602518 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (input) | Final outcome | 8 | 0.426527449861 | 0.426527449861 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (input) | Treatments | 32 | 0.59375 | 0.59375 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Factual Q | 32 | 0.00244446378201 | 0.00244446378201 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Targeted Q | 32 | -0.205079595791 | -0.205079597654 | 5.960464478e-08 | 1.862645149e-09 |
| Forward (eval) | Intervention Q | 32 | -0.0223348818254 | -0.0223348818254 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Propensity | 32 | 0.506878808141 | 0.506878808141 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Total loss | 1 | 1.42288422585 | 1.42288422585 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Outcome loss | 1 | 0.342530339956 | 0.342530369759 | 2.980232239e-08 | 2.980232239e-08 |
| Forward (eval) | Treatment loss | 1 | 0.678603827953 | 0.678603827953 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Targeting loss | 1 | 0.40175011754 | 0.40175011754 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (eval) | Gradients | 2665 | 0.000876307189797 | 0.000876307274968 | 2.384185791e-07 | 1.371815132e-10 |
| Forward (train) | Factual Q | 32 | 0.00399838213343 | 0.00399838213343 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (train) | Targeted Q | 32 | -0.205194765003 | -0.205194765935 | 1.192092896e-07 | 8.381903172e-09 |
| Forward (train) | Intervention Q | 32 | -0.0244051979389 | -0.0244051979389 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (train) | Propensity | 32 | 0.507457470521 | 0.507457470521 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (train) | Total loss | 1 | 1.42229664326 | 1.42229676247 | 1.192092896e-07 | 1.192092896e-07 |
| Forward (train) | Outcome loss | 1 | 0.343549072742 | 0.343549072742 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (train) | Treatment loss | 1 | 0.676288843155 | 0.676288843155 | 0.000000000e+00 | 0.000000000e+00 |
| Forward (train) | Targeting loss | 1 | 0.402458786964 | 0.402458846569 | 5.960464478e-08 | 5.960464478e-08 |
| Forward (train) | Gradients | 2665 | 0.000807321228185 | 0.000807321213539 | 5.960464478e-08 | 1.225603834e-10 |
| Training | Training loss, step 1 | 1 | 1.42226004601 | 1.42226016521 | 1.192092896e-07 | 1.192092896e-07 |
| Training | Adam update, step 1 | 3082 | -0.00183611618451 | -0.00183611619154 | 2.980232239e-08 | 5.084199324e-11 |
| Training | Training loss, step 2 | 1 | 1.4132784605 | 1.4132784605 | 0.000000000e+00 | 0.000000000e+00 |
| Training | Adam update, step 2 | 3082 | -0.00181117103563 | -0.00181117100525 | 2.980232239e-08 | 1.101261748e-10 |
| Training | Training loss, step 3 | 1 | 1.40495324135 | 1.40495324135 | 0.000000000e+00 | 0.000000000e+00 |
| Training | Adam update, step 3 | 3082 | -0.0017940296951 | -0.00179402965391 | 2.980232239e-08 | 1.330541762e-10 |
| Training | Mean outcome (dropout off, rescale off) | 1 | -0.359841734171 | -0.359841763973 | 2.980232239e-08 | 2.980232239e-08 |
| Training | Mean outcome (dropout off, rescale on) | 1 | -0.411987662315 | -0.411987662315 | 0.000000000e+00 | 0.000000000e+00 |
| Training | Mean outcome (dropout on, rescale off) | 1 | -0.356933623552 | -0.356933623552 | 0.000000000e+00 | 0.000000000e+00 |
| Training | Mean outcome (dropout on, rescale on) | 1 | -0.409054875374 | -0.409054875374 | 0.000000000e+00 | 0.000000000e+00 |

Generated from the project's numerical comparison tests with generated test tensors. No MIMIC data was used.
