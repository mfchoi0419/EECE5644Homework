set terminal pngcairo size 1200,800 enhanced font "Arial,12"

set datafile separator ","

set output "plots/gmm_iterations.png"

set title "Average EM Iterations by Model Order"

set xlabel "Number of Gaussian Components (K)"

set ylabel "Average EM Iterations"

set xtics 1

set yrange [0:110]

set grid

set key top left

plot "data/gmm_cv_results.csv" every ::1 \
    using 1:4 with linespoints \
    lw 2 pt 7 ps 1.2 lc rgb "blue" \
    title "Average Iterations", \
    100 with lines dt 2 lw 2 lc rgb "red" \
    title "Maximum Iterations"

unset output