$ ! STORY.COM -- write a story together with a TinyStories model on a VAX
$ !
$ !   @STORY [model] [temperature] [memory]
$ !     model: SMALL  stories260K int8 (fits a VAX-11/780)        (default)
$ !            MEDIUM stories15M int8
$ !            LARGE  stories42M int8 (fits an 80 MB VAXstation 4000/60)
$ !     temperature default 0.8; memory = story length in tokens
$ !     (defaults: SMALL 512, MEDIUM 256, LARGE 384 -- LARGE's KV cache grows 32 KB per token)
$ !
$ dir = F$PARSE(F$ENVIRONMENT("PROCEDURE"),,,"DEVICE") + F$PARSE(F$ENVIRONMENT("PROCEDURE"),,,"DIRECTORY")
$ vaxrun := $'dir'VAXRUN.EXE
$ model = F$EDIT(P1, "UPCASE,TRIM")
$ IF model .EQS. "" THEN model = "SMALL"
$ temp = P2
$ IF temp .EQS. "" THEN temp = "0.8"
$ IF model .EQS. "SMALL"  THEN GOTO small
$ IF model .EQS. "MEDIUM" THEN GOTO medium
$ IF model .EQS. "LARGE"  THEN GOTO large
$ WRITE SYS$OUTPUT "Unknown model ''model' (use SMALL, MEDIUM or LARGE)"
$ EXIT
$small:
$ ckpt = dir + "S260K.VQ8"
$ tok = dir + "TOK512.BIN"
$ mem = "512"
$ GOTO run
$medium:
$ ckpt = dir + "S15M.VQ8"
$ tok = dir + "TOKENIZER.BIN"
$ mem = "256"
$ GOTO run
$large:
$ ckpt = dir + "S42M.VQ8"
$ tok = dir + "TOKENIZER.BIN"
$ mem = "384"
$run:
$ IF P3 .NES. "" THEN mem = P3
$ WRITE SYS$OUTPUT ""
$ DEFINE/USER_MODE SYS$INPUT SYS$COMMAND
$ vaxrun 'ckpt' -z 'tok' -m story -n 'mem' -t 'temp'
$ EXIT
