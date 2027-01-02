# Storage and earlier score work per request

Count array payloads at width 640 over 12,288 earlier events and 4,096 recent states. A key excludes its one-byte write surprise. Earlier events include both. The shared book contains the FP32 mean, directions, cuts and reconstruction values. Recent storage includes the BF16 crop and four bytes per ID for the whole history. Each row pays for one full book. Multiple requests could share it.

| Arm | Axes | Key bytes | Earlier events | Shared book | Recent and IDs | Total bytes |
|---|---:|---:|---:|---:|---:|---:|
| M | 480 | 160 | 1,978,368 | 1,260,160 | 5,308,416 | 8,546,944 |
| D4 | 320 | 160 | 1,978,368 | 861,440 | 5,308,416 | 8,148,224 |
| D2 | 640 | 160 | 1,978,368 | 1,658,880 | 5,308,416 | 8,945,664 |
| Raw | 640 | 160 | 1,978,368 | 1,658,880 | 5,308,416 | 8,945,664 |
| Z | 480 | 1,920 | 23,605,248 | 1,260,160 | 5,308,416 | 30,173,824 |
| T | 480 | 160 | 1,978,368 | 1,260,160 | 5,308,416 | 8,546,944 |
| H | 240 | 80 | 995,328 | 631,360 | 5,308,416 | 6,935,104 |

For reference, 12,288 BF16 keys alone take 15,728,640 bytes. M divides those key bytes by eight. Its complete earlier payload including surprise is 1,978,368 bytes. This ratio applies only to earlier key storage. Z includes even the unused cuts and reconstruction values of the book it holds.

## Forming earlier dot products

| Arm | Write projection MAC | Query projection MAC | Table or direct MAC | Gather and add |
|---|---:|---:|---:|---:|
| M | 3,774,873,600 | 79,422,720 | 31,703,040 | 507,248,640 |
| D4 | 2,516,582,400 | 53,003,520 | 21,135,360 | 507,248,640 |
| D2 | 5,033,164,800 | 105,841,920 | 42,270,720 | 507,248,640 |
| Raw | 0 | 165,120 | 42,270,720 | 507,248,640 |
| Z | 3,774,873,600 | 79,422,720 | 1,521,745,920 | 0 |
| T | 3,774,873,600 | 79,422,720 | 31,703,040 | 507,248,640 |
| H | 1,887,436,800 | 39,793,920 | 15,851,520 | 253,624,320 |

One MAC counts one multiply and accumulate. Charge one write per earlier event and 258 queries including projection of the mean. Raw skips both identity products. Each packed byte indexes a table of 256 values. Z reads every projected coordinate directly. A dense reference would use 2,028,994,560 MACs for the earlier dot products.

The codes still require a scan of every earlier event. The reference uses FP64 intermediates and materializes the earlier matrix of FP32 scores. Counts exclude training, the neural pass, surprise and recent products, comparisons and packing, conversions, offsets, later scoring, scratch space and allocator overhead. They cannot establish end-to-end speed, peak memory or a bounded total history.
