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
$ ! guard against a misplaced argument: temperatures above 2 give random gibberish
$ t_int = F$ELEMENT(0, ".", temp)
$ IF t_int .EQS. "" THEN t_int = "0"
$ t_frac = F$ELEMENT(1, ".", temp)
$ IF t_frac .EQS. "." .OR. t_frac .EQS. "" THEN t_frac = "0"
$ IF F$TYPE(t_int) .NES. "INTEGER" .OR. F$TYPE(t_frac) .NES. "INTEGER" THEN GOTO bad_temp
$ IF F$INTEGER(t_int) .GT. 2 .OR. (F$INTEGER(t_int) .EQ. 2 .AND. F$INTEGER(t_frac) .NE. 0) THEN GOTO bad_temp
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
$bad_temp:
$ WRITE SYS$OUTPUT "Temperature ''temp' is not between 0 and 2 (0.8 is a good choice)."
$ WRITE SYS$OUTPUT "Usage: @STORY [SMALL|MEDIUM|LARGE] [temperature] [memory]"
$ EXIT
