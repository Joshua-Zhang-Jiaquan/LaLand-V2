# Original and temporary QR7 commitments

**32 original cards plus 32 temporary QR7 cards** were committed at the January 1 check. Transfer has **69:20:00** H100-hours remaining after full reservations.

## UTC timeline

Only QR7 has the additional 32-card allowance from 2027-01-01T01:16:00Z until 2027-01-03T01:16:00Z. The original cap stays at 32. Both pools count queued requests. The temporary allowance leaves all phase and campaign limits unchanged.

The eight-card QR7 profile ran under this allowance. It was committed from 2027-01-01T01:19:40Z to 2027-01-01T01:22:47Z. Its 85 billed seconds already contribute 680 H100-seconds to diagnosis. It had closed before the transfer bookings.

| Created UTC | Cards before | Cards after | Reserved minutes | Sampled seconds |
|---|---:|---:|---:|---:|
| 2027-01-01T01:25:38Z | 32 | 40 | 2,870 | 45 |
| 2027-01-01T01:25:45Z | 40 | 48 | 2,870 | 44 |
| 2027-01-01T01:25:49Z | 48 | 56 | 2,870 | 42 |
| 2027-01-01T01:25:54Z | 56 | 64 | 2,870 | 43 |

All four were queued at 2027-01-01T01:27:48Z and running at 2027-01-01T01:28:25Z. Elapsed readings span 2027-01-01T01:29:06Z through 2027-01-01T01:29:07Z. None is a final bill.

**Early release is required.** The latest full-duration start was 2027-01-01T01:26:00Z. All four remained queued after that instant. The authorization expires before any full runtime could finish. No release is assumed here.

## Budget in H100-hours

Amounts use exact hours, minutes and seconds. The [original account](../stage_account/TABLES.md) uses F1, F2, H1 and H2 cutoffs `9+ 9+ 9+ 9+` with 32 reader cards held. The [booking snapshot](at_booking.json) preserves the earlier 32-card reader count. Only the four additional transfer holds use the [external observation](external.json).

| Phase | Original paid | Original holds | Additional QR7 paid | QR7 holds | Limit | Room |
|---|---:|---:|---:|---:|---:|---:|
| diagnose | 44:47:52 | 0:00:00 | 0:00:00 | 0:00:00 | 500:00:00 | 455:12:08 |
| screen | 572:49:36 | 0:00:00 | 0:00:00 | 0:00:00 | 900:00:00 | 327:10:24 |
| finalist | 387:21:04 | 0:00:00 | 0:00:00 | 0:00:00 | 500:00:00 | 112:38:56 |
| confirmation | 0:00:00 | 0:00:00 | 0:00:00 | 0:00:00 | 2,400:00:00 | 2,400:00:00 |
| transfer | 0:00:00 | 0:00:00 | 0:00:00 | 1,530:40:00 | 1,600:00:00 | 69:20:00 |
| evaluate | 9:01:04 | 0:00:00 | 0:00:00 | 0:00:00 | 900:00:00 | 890:58:56 |
| reserve | 0:00:00 | 272:00:00 | 0:00:00 | 0:00:00 | 700:00:00 | 428:00:00 |
| **Campaign** | 1,013:59:36 | 272:00:00 | 0:00:00 | 1,530:40:00 | 7,500:00:00 | 4,683:20:24 |

Each open request holds its entire duration. An authenticated terminal record replaces its hold with billed time once. This snapshot grants no training credit or dispatch authority.
