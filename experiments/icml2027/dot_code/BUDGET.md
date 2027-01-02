# Cost of one projected archive

All rows use 12,288 earlier events, 4,096 recent states and 258 address queries at width 640. Sizes count array elements in bytes. The shared book includes one FP32 mean, the FP32 basis, FP32 cuts and reconstruction values plus one FP64 scale. Even Z is charged for the entire book used in this implementation.

| Code | Axes | Earlier events | Shared book | Recent states and IDs | One request |
|---|---:|---:|---:|---:|---:|
| C2 | 160 | 503,808 | 416,648 | 5,308,416 | 6,228,872 |
| C1 | 320 | 503,808 | 825,608 | 5,308,416 | 6,637,832 |
| C4 | 80 | 503,808 | 217,288 | 5,308,416 | 6,029,512 |
| C8 | 40 | 503,808 | 186,728 | 5,308,416 | 5,998,952 |
| T | 160 | 503,808 | 416,648 | 5,308,416 | 6,228,872 |
| Z | 160 | 7,876,608 | 416,648 | 5,308,416 | 13,601,672 |
| A | 160 | 503,808 | 416,648 | 5,308,416 | 6,228,872 |

All packed codes use 40 bytes per position plus one byte of write surprise. Z stores 160 FP32 coordinates and one byte. Earlier BF16 keys alone cost 15,728,640 bytes. Cluster uses 506,880 bytes including its selectors and confidence. The per-request comparison includes all 16,384 IDs at four bytes each. Multiple requests can share a book. Each row stands alone.

## Earlier address scores

| Code | Encode MAC | Query MAC | Table or direct MAC | Gather and add |
|---|---:|---:|---:|---:|
| C2 | 1,258,291,200 | 26,584,320 | 10,567,680 | 126,812,160 |
| C1 | 2,516,582,400 | 53,003,520 | 21,135,360 | 126,812,160 |
| C4 | 629,145,600 | 13,374,720 | 5,283,840 | 126,812,160 |
| C8 | 314,572,800 | 6,769,920 | 2,641,920 | 126,812,160 |
| T | 1,258,291,200 | 26,584,320 | 10,567,680 | 126,812,160 |
| Z | 1,258,291,200 | 26,584,320 | 507,248,640 | 0 |
| A | 1,258,291,200 | 26,584,320 | 10,567,680 | 126,812,160 |

A MAC is a multiply-accumulate. Encoding includes the projection of every earlier key. Query work includes the mean and all retained directions. For each packed address, the reader builds 40 tables of 256 entries using 320 / bits coordinates in total, then retrieves and adds one term per byte and event. Z multiplies by all retained coordinates directly. Exact BF16 keys with FP32 dots would use 258 × 12,288 × 640 = 2,028,994,560 MACs for the earlier events alone.

These counts leave out training, the neural pass, confidence computation, recent products, comparisons and packing, precision conversions, scale and offset operations, subsequent event scoring, scratch buffers and allocator overhead. The Python reader uses FP64 intermediates. It materializes the old score matrix in FP32. Neither peak memory nor elapsed time follows from stored bytes or MACs.
