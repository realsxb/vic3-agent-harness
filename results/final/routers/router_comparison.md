| router | pass | fail | error | slm_route_ratio | llm_route_ratio | local_tokens | cloud_tokens | latency_ms_total | latency_ms_mean | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adapter | skip | skip | skip | skip | skip | skip | skip | skip | skip | torch_unavailable |
| always_llm | 3 | 0 | 0 | 0.0 | 1.0 | 0 | 0 | 3.0 | 1.0 |  |
| always_slm | 3 | 0 | 0 | 1.0 | 0.0 | 0 | 0 | 3.0 | 1.0 |  |
| heuristic | 3 | 0 | 0 | 0.75 | 0.25 | 0 | 0 | 3.0 | 1.0 |  |
