# Combined D2 diagnostic charges

Arithmetic passed 5/5 comparisons and reproduced 5/5 exactly. Generated inputs and metrics matched the earlier graph candidate. The timing envelope passed the capacity and two-update checks.

The seven previous bills used 15:07:28.000 of H100 time. This series adds **4:40:08.000** for a cumulative 19:47:36.000. Each allocation uses eight original H100s at priority 4 and earns zero training credit.

Times use hours, minutes, seconds and milliseconds. Wall limits and bills refer to one node. Costs and balances use H100 time.

| Study | Status | Wall limit | Billed wall | Overrun | H100 cost | Capacity | Budget |
|---|---|---:|---:|---:|---:|---|---|
| numerical | job_succeeded | 0:30:00.000 | 0:07:08.000 | 0:00:00.000 | 0:57:04.000 | within | within |
| throughput | job_succeeded | 2:00:00.000 | 0:27:53.000 | 0:00:00.000 | 3:43:04.000 | within | within |

The tighter budget determines room. Each actual bill replaces its own reservation before any later booking.

| Study | H100 booking | Room at booking | Room after bill |
|---|---:|---:|---:|
| numerical | 4:00:00.000 | 436:04:40.000 | 439:07:36.000 |
| throughput | 16:00:00.000 | 423:07:36.000 | 435:24:32.000 |

The campaign includes diagnosis and retains the transfer hold for 32 QR7 cards.

| Scope | Opening paid | Paid after | QR7 held | Limit | Room |
|---|---:|---:|---:|---:|---:|
| diagnose | 59:55:20.000 | 64:35:28.000 | 0:00:00.000 | 500:00:00.000 | 435:24:32.000 |
| campaign | 1206:01:20.000 | 1210:41:28.000 | 1530:40:00.000 | 7500:00:00.000 | 4758:38:32.000 |

Reviewers still need the private receipt links, identical release and full state and timing comparisons. This ledger grants no authority to run work.

## SHA-256 commitments

- Reader history `854900121854c3fde39c515218acce759c636e9cd27934110de70784b537cbb8`
- Previous invoice `42d2c7c7ea3a93cd9b9755015dae403d59701eaf686085292399d6518b26d1b9`
- Component result `b1d3390e93e672ec6629bf2f434827abd190cd91c8ab819f42d95142b7aaa0e6`
- Prior arithmetic `c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b`
- Design `01f257d8145556100d438604117b286eefecf1e1f9b22f0f71276d262a975611`
- Combined invoice `9138b5652ecb630dea4418c29349fad6aadb3b29a100786a90c8e78caaaa4684`
- Arithmetic `6476582d61396caa18315ca7e546180c461ef56aa28f38b0f568291983e78d65`
- Timing `50faf577fa8794fdd356043fb1d019365e8aad14c5ec7df037b3ad975513d487`
