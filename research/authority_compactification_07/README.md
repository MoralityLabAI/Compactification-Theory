# AC-07: exact one-bit live-state frontier for monotone expiry

2026-12-15. Parent [AC-06](../authority_compactification_06/README.md), commit 70734116b76b7a67cd10d853d64b93faadb0e7af. Evidence: a mathematical proof for arbitrary finite uniform expiry rosters and exact finite executable checks.

## 1. Contract

Retain AC-06's fixed public stream, ideal fresh single-bit oracle and exact decision requirement. Initial timer values r=0,...,n-1 occur once each. At public step t=0,...,n-2, the required output is g_t(r)=1[r>t]. The encoder initially sees r, and its decoder can retain one bit between steps. It may use the public step, its code, and the exact current answer to choose the next code. There is no retained answer history or other state-dependent side information. Query work is the number of oracle calls across the complete n(n-1)-decision roster. The oracle and encoder are trusted. Code description, trusted storage, public timing, and physical execution costs remain outside this abstract work measure. All grants are determined by this declared timer, without exogenous changes.

## 2. Theorem AC-07A: optimum conditional on initial code sizes

Suppose the two initial code classes have positive sizes x<=y, x+y=n. Optimize over both initial assignments with those sizes and every exact deterministic one-bit update policy. Define f(m)=m(m+1)/2-1 for integers m>=1. Then

    C(n;x,y) = x(x-1)+f(y).

If only one initial code is used, the optimum is f(n). These are exact work optima, not asymptotic bounds.

### Attainment

Encode r<x in the first class and r>=x in the second. Keep that code through step x-1. At steps 0,...,x-2 the first class is mixed and costs x queries; the other is constant positive. At step x-1 both classes are constant. After that, keep all expired states in the first class. The second class contains precisely the remaining unexpired states before each step. When a member expires, query that mixed class and move the newly expired state into the first class. Its costs are y,y-1,...,2. Both the initial partition and every subsequent update use at most two code classes. The total is x(x-1)+f(y). With one initial class, the same expiry-and-merge rule after the first answer attains f(n).

### Lower bound

Call a timer unexpired at the beginning of step t when r>=t (including the timer whose decision becomes zero at t). All unexpired members of an initial class have seen identical previous answers. They cannot split into separate codes. Two unexpired groups from different initial classes can merge but cannot separate again while they both remain unexpired. Once there is only one unexpired code class, every subsequent step until the last must query all n-t unexpired states in that class, since it contains the current expiry and at least one future expiry. Additional expired states in that class only increase work.

Before the first coalescence of two still-unexpired groups, or the first exhaustion of either original group, let a_t,b_t be their remaining unexpired counts. They sum to n-t. At any step in this prefix, the current expiry belongs to a group with another unexpired member that survives the step. Its code class is mixed. If the expiring group has size a_t, the work is at least a_t+t=n-b_t: any of the t previously expired states placed in the other code class makes that class mixed as well, in which case both classes are queried. The symmetric bound holds when the expiring group has size b_t.

Each such expiry reduces the product a_t*b_t by the other group's unexpired count. Summing these lower bounds over the first s non-exhausting, pre-coalescence steps gives

    prefix work >= n*s - x*y + a_s*b_s.

In a coalescence case, a_s,b_s denote the counts of the two original groups just before identifying their surviving members in the same code.

Case E (first exhaustion at step s): Both groups are present at its beginning and the expiring group has only one unexpired member. Thus a_s*b_s=n-s-1, and s>=x-1. Use zero as a lower bound on work at the exhaustion step. The remaining suffix costs at least f(n-s-1), giving

    H(s)= n*s - x*y + n-s-1 + f(n-s-1).

The first exhaustion or coalescence occurs no later than step n-2, since only two timers remain at that step. For x-1<=s<n-2, H(s+1)-H(s)=s>=0. At s=x-1, H(s)=x(x-1)+f(y).

Case M (first coalescence before step s): Both original groups have at least one unexpired member. The suffix now costs at least f(n-s). For s>=x-1, a_s*b_s>=n-s-1, so the lower bound is at least H(s). For s<x-1, the product is at least (x-s)*y. Indeed a_s lies between x-s and x when the initial smaller group has size x; the product a_s*(n-s-a_s) is concave and its smaller endpoint value is (x-s)*y. The total is therefore at least

    x*s + f(n-s).

This expression decreases as s increases to x-1: its forward difference is x-(n-s)<=0 in that range. Its value at x-1 is x(x-1)+f(y+1), which is at least the desired lower bound. This covers every possible first event. If there is only one initial code, the single-unexpired-group bound applies from t=0 and yields f(n). QED.

The argument includes arbitrary nonconsecutive initial code classes and arbitrary legal time-indexed update maps. It does not assume the attaining threshold partition is optimal. Independent randomization among exact deterministic policies cannot reduce the expected complete-roster cost below the deterministic optimum. The proof is not yet Lean formalized.

## 3. Corollary AC-07B: unrestricted initial encoding

Minimize x(x-1)+f(n-x) over 1<=x<=floor(n/2). Its forward difference is 3*x-n. The choice x=ceil(n/3) attains the minimum for n>=2. The one-code option cannot improve it (the x=1 construction already improves f(n)). Substitution by n modulo three yields

    C_1(n) = floor(n^2/3)-1, n>=2.

For even n, AC-06's optimal frozen-code and unrestricted-growing-history comparators have costs n*(n/2-1) and n^2/4+n/2-2 respectively. Therefore, as even n grows,

    C_1 / C_frozen -> 2/3,
    C_1 / C_history -> 4/3.

The growing-history comparator can exceed the one-bit live cap. The ratios concern aggregate oracle calls on this finite uniform timer roster; they are not measured accelerator speedups or real service latency.

| Initial timer states | Frozen one-bit work (even n) | Exact adaptive one-bit work | Growing-history work (even n) |
|---:|---:|---:|---:|
| 4 | 4 | 4 | 4 |
| 8 | 24 | 20 | 18 |
| 16 | 112 | 84 | 70 |
| 32 | 480 | 340 | 270 |
| 64 | 1984 | 1364 | 1054 |
| 128 | 8064 | 5460 | 4158 |

The large-roster values are evaluated from the proved formulas, with constructive one-bit policy replay for every n through 128. Full partition optimization is executed only through n=16.

## 4. Executable audit

The standard-JavaScript reference independently computes the AC-06 Bellman recurrence specialized to at most two code classes, using an odd bitmask for the class containing state zero and its complement for the other. Every post-decision refined atom must be assigned intact to one next code. All possible such assignments are enumerated. A second implementation scans all candidate next masks and checks containment, rather than constructing assignments.

* Full DP for every n=2,...,16; 917,506 time-indexed partition states and 6,292,224 legal transitions.
* 65,534 initial partitions checked against the size-conditioned lower bound. The optimal value for every initial-size stratum equals AC-07A, including the single-class stratum.
* Seven complete independent successor-scan comparisons (n=2,...,8): all initial values and legal transition counts agree.
* Constructive one-bit witness for every n=2,...,128: 127 cases, 699,008 complete-roster decisions, exact output and retained-code membership on every step; observed query work equals both the witness formula and the global optimum formula.
* The n=8 optimum is 20, agreeing with AC-06. At n=4 the adaptive advantage is zero.

An initial exploratory Python DP independently computed optimum values for n=2,...,16 before the proof was developed; the shipped JS reference checks the stronger size-conditioned statement. Its functions and receipt were executed/generated in the V8 tool isolate. Standalone Node and hosted CI have not independently run. Remote source and receipt were fetched and compared exactly with the generated strings at commit 550325fb77f7ab89111f33a7f8f48f224d8c8362. Source blob e605a6b5f71378266c18eddff61337ffad557661; receipt blob e827a40a13f999750da862fc97c59517eb3eff32.

Reproduce from repository root:

    node research/authority_compactification_07/check.mjs > /tmp/ac07.json
    cmp /tmp/ac07.json research/authority_compactification_07/receipt.json

## 5. Scope and next mathematical question

AC-07 converts the exponential partition reference into a closed-form optimum for the one-bit monotone expiry family. It distinguishes the value of retaining an authoritative answer from that of storing an unbounded trace. It does not establish a general compactification bound for arbitrary recurrence, weighted or correlated workloads, unknown event sequences, more than two live codes, or learned representations.

The next theoretical gate is a K-code extension of the prefix product argument, with possible simultaneous surviving groups, expired-state mass allocation, and multiple coalescence events. Keep the unrestricted-history bound, frozen baseline, and exact DP as separate comparators. The original compact-model capability and monitorability studies still require separately metered neural evidence.

All fixtures and the uniform expiry law were researcher-chosen. No neural model, GPU, protected evaluation, production authorization service, cryptographic implementation, or real external action was used. Root AGENTS.md returned 404 at the parent; the repository owner previously authorized this branch. The receipt proves finite calculation parity within this model, not actual service safety.
