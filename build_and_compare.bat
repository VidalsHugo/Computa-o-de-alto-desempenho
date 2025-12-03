@echo off
REM build_and_compare.bat
REM Script batch para compilar e comparar versões serial, MPI e híbrida no Windows

setlocal EnableDelayedExpansion

REM Parâmetros padrão
set M=512
set N=100000
set MAX_ITER=20
set TOL=1e-6
set NP=2
set NT=4

REM Processar argumentos de linha de comando
:parse_args
if "%1"=="" goto end_args
if /i "%1"=="M" set M=%2& shift& shift& goto parse_args
if /i "%1"=="N" set N=%2& shift& shift& goto parse_args
if /i "%1"=="MAX_ITER" set MAX_ITER=%2& shift& shift& goto parse_args
if /i "%1"=="TOL" set TOL=%2& shift& shift& goto parse_args
if /i "%1"=="NP" set NP=%2& shift& shift& goto parse_args
if /i "%1"=="NT" set NT=%2& shift& shift& goto parse_args
if /i "%1"=="clean" goto clean
if /i "%1"=="help" goto help
shift
goto parse_args
:end_args

echo =================================================================
echo  COMPILACAO E COMPARACAO: Serial vs MPI vs Hibrido (IPM)
echo =================================================================
echo Parametros:
echo   M = %M%
echo   N = %N%
echo   MAX_ITER = %MAX_ITER%
echo   TOL = %TOL%
echo   MPI Processes = %NP%
echo   OMP Threads = %NT%
echo =================================================================
echo.

REM Configuração de caminhos
set "MPI_INCLUDE=C:\Program Files (x86)\Microsoft SDKs\MPI\Include"
set "MPI_LIB=C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64"

echo [COMPILACAO]
echo.

REM Compilar versão serial
echo Compilando versao SERIAL...
gcc -O3 -Wall bench_serial_ipm_syrk.c -o bench_serial_ipm.exe -lm
if %errorlevel% neq 0 (
    echo ERRO: Falha na compilacao serial
    exit /b 1
)
echo + bench_serial_ipm.exe compilado com sucesso
echo.

REM Compilar versão MPI
echo Compilando versao MPI...
gcc -O3 -Wall bench_mpi_ipm_syrk.c -o bench_mpi_ipm.exe -I"%MPI_INCLUDE%" -L"%MPI_LIB%" -lmsmpi -lm
if %errorlevel% neq 0 (
    echo ERRO: Falha na compilacao MPI
    exit /b 1
)
echo + bench_mpi_ipm.exe compilado com sucesso
echo.

REM Compilar versão OpenMP
echo Compilando versao OPENMP...
gcc -O3 -Wall -fopenmp bench_openmp_ipm_syrk.c -o bench_openmp_ipm.exe -lm
if %errorlevel% neq 0 (
    echo ERRO: Falha na compilacao OpenMP
    exit /b 1
)
echo + bench_openmp_ipm.exe compilado com sucesso
echo.

REM Compilar versão híbrida
echo Compilando versao HIBRIDA (MPI+OpenMP)...
gcc -O3 -Wall -fopenmp bench_hybrid_ipm_syrk_v3.c -o bench_hybrid_mpi.exe -I"%MPI_INCLUDE%" -L"%MPI_LIB%" -lmsmpi -lm
if %errorlevel% neq 0 (
    echo ERRO: Falha na compilacao hibrida
    exit /b 1
)
echo + bench_hybrid_mpi.exe compilado com sucesso
echo.

echo =================================================================
echo Todas as compilacoes concluidas com sucesso!
echo =================================================================
echo.

echo =================================================================
echo [EXECUCAO E COMPARACAO]
echo =================================================================
echo.

REM Executar versão serial
echo -----------------------------------------------------------------
echo ^>^>^> VERSAO SERIAL ^<^<^<
echo -----------------------------------------------------------------
bench_serial_ipm.exe %M% %N% %MAX_ITER% %TOL%
echo.

REM Executar versão MPI
echo -----------------------------------------------------------------
echo ^>^>^> VERSAO MPI (%NP% processos) ^<^<^<
echo -----------------------------------------------------------------
mpiexec -n %NP% bench_mpi_ipm.exe %M% %N% %MAX_ITER% %TOL%
echo.

REM Executar versão OpenMP
echo -----------------------------------------------------------------
echo ^>^>^> VERSAO OPENMP (%NT% threads) ^<^<^<
echo -----------------------------------------------------------------
set OMP_NUM_THREADS=%NT%
bench_openmp_ipm.exe %M% %N% %MAX_ITER% %TOL%
echo.

REM Executar versão híbrida
echo -----------------------------------------------------------------
set /a TOTAL_CORES=%NP% * %NT%
echo ^>^>^> VERSAO HIBRIDA (%NP% x %NT% = %TOTAL_CORES% cores) ^<^<^<
echo -----------------------------------------------------------------
set OMP_NUM_THREADS=%NT%
mpiexec -n %NP% bench_hybrid_mpi.exe %M% %N% %MAX_ITER% %TOL%
echo.

echo =================================================================
echo Comparacao concluida!
echo =================================================================
goto end

:clean
echo Removendo executaveis...
if exist bench_serial_ipm.exe del bench_serial_ipm.exe
if exist bench_mpi_ipm.exe del bench_mpi_ipm.exe
if exist bench_openmp_ipm.exe del bench_openmp_ipm.exe
if exist bench_hybrid_mpi.exe del bench_hybrid_mpi.exe
echo Limpeza concluida!
goto end

:help
echo Script batch para benchmarks IPM com C = I + X*diag(theta)*X^T
echo.
echo Uso:
echo   build_and_compare.bat [opcoes]
echo.
echo Opcoes:
echo   M ^<valor^>        - Tamanho da matriz (linhas), padrao=512
echo   N ^<valor^>        - Numero de colunas, padrao=100000
echo   MAX_ITER ^<valor^> - Numero maximo de iteracoes IPM, padrao=20
echo   TOL ^<valor^>      - Tolerancia de convergencia, padrao=1e-6
echo   NP ^<valor^>       - Numero de processos MPI, padrao=4
echo   NT ^<valor^>       - Numero de threads OpenMP, padrao=4
echo   clean           - Remove executaveis
echo   help            - Mostra esta mensagem
echo.
echo Exemplos:
echo   build_and_compare.bat
echo   build_and_compare.bat M 256 N 50000
echo   build_and_compare.bat MAX_ITER 10 TOL 1e-4
echo   build_and_compare.bat NP 2 NT 4
echo   build_and_compare.bat clean
goto end

:end
endlocal
