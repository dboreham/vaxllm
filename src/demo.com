$ ! DEMO.COM -- TinyStories language models on a VAX
$ !
$ !   @DEMO [model] [prompt] [steps] [temperature]
$ !     model: SMALL  stories260K int8 (0.3 MB; fits a VAX-11/780)   (default)
$ !            MEDIUM stories15M int8 (19 MB)
$ !            LARGE  stories42M int8 (50 MB; fits an 80 MB VAXstation 4000/60)
$ !     prompt default "Once upon a time"; steps default 128; temperature default 0.8 (0 = greedy)
$ !
$ dir = F$PARSE(F$ENVIRONMENT("PROCEDURE"),,,"DEVICE") + F$PARSE(F$ENVIRONMENT("PROCEDURE"),,,"DIRECTORY")
$ vaxrun := $'dir'VAXRUN.EXE
$ model = F$EDIT(P1, "UPCASE,TRIM")
$ IF model .EQS. "" THEN model = "SMALL"
$ prompt = P2
$ IF prompt .EQS. "" THEN prompt = "Once upon a time"
$ steps = P3
$ IF steps .EQS. "" THEN steps = "128"
$ temp = P4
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
$ GOTO run
$medium:
$ ckpt = dir + "S15M.VQ8"
$ tok = dir + "TOKENIZER.BIN"
$ GOTO run
$large:
$ ckpt = dir + "S42M.VQ8"
$ tok = dir + "TOKENIZER.BIN"
$run:
$ WRITE SYS$OUTPUT ""
$ vaxrun 'ckpt' -z 'tok' -n 'steps' -t 'temp' -i "''prompt'"
$ EXIT
$bad_temp:
$ WRITE SYS$OUTPUT "Temperature ''temp' is not between 0 and 2 (0.8 is a good choice)."
$ WRITE SYS$OUTPUT "Usage: @DEMO [SMALL|MEDIUM|LARGE] [prompt] [steps] [temperature]"
$ EXIT
