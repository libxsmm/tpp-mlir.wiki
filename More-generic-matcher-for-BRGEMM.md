
`[I][i][J][j] += [I][i][K][k] * [K][k][J][j]`

BRGEMM on:

`[..][i][..][j] += [..][i][K][k] * [K][k][..][j]`

`batch = K`

`lda = 1`

`ldb = J * j`

`ldc = J * j` 

`m = i`

`n = j`

`k = small k`

Parallelize on the "others" parallel dimensions.