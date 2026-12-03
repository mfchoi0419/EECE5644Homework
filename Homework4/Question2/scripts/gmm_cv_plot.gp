set terminal pngcairo size 1200,800 enhanced font "Arial,12"

set datafile separator ","

set output "plots/gmm_cv_results.png"

set title "GMM Model Order Selection - 10-Fold Cross-Validation"

set xlabel "Number of Gaussian Components (K)"

set ylabel "Average Log-Likelihood"

set xtics 1

set grid

set key bottom right

stats "data/gmm_cv_results.csv" every ::1 \
    using 3 nooutput

bestLL = STATS_max

plot "data/gmm_cv_results.csv" every ::1 \
    using 1:2 with linespoints \
    lw 2 pt 7 ps 1.2 lc rgb "blue" \
    title "Training Log-Likelihood", \
    "" every ::1 using 1:3 with linespoints \
    lw 2 pt 7 ps 1.2 lc rgb "red" \
    title "Validation Log-Likelihood", \
    "" every ::1 using 1:($3 == bestLL ? $3 : 1/0) \
    with points pt 7 ps 2.5 lc rgb "green" \
    title "Optimal Model Order"

unset output