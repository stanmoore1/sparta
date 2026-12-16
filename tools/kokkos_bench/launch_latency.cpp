/* ----------------------------------------------------------------------
   SPARTA - Stochastic PArallel Rarefied-gas Time-accurate Analyzer
   http://sparta.sandia.gov

   Kernel-launch micro benchmark for the split Kokkos move, see README
------------------------------------------------------------------------- */

#include <Kokkos_Core.hpp>
#include <cstdio>

typedef Kokkos::DefaultExecutionSpace Device;

// a light per-particle kernel: a straight-line move of an 80-byte particle

struct Part {
  double x[3],v[3];
  double pad[3];
  int icell,flag;
};

int main(int argc, char **argv)
{
  Kokkos::initialize(argc,argv);
  {
    Device space;
    const int concurrency = space.concurrency();
    const double dt = 1.0e-9;

    Kokkos::View<int,Device> d_count("count");
    auto h_count = Kokkos::create_mirror_view(d_count);
    Kokkos::View<int*,Device> d_list("list",1);

    printf("device %s, concurrency %d\n",Device::name(),concurrency);
    printf("%10s %12s %12s %12s %12s %12s %14s\n","particles","move ns/p",
           "queued us","fenced us","count us","empty us","breakeven@0.1ns");

    for (int n = 1000; n <= 10000000; n *= 10) {
      Kokkos::View<Part*,Device> d_part("part",n);

      // fewer repeats for the large sizes, to bound the run time

      const int nrep = n <= 100000 ? 1000 : 100000000/n;

      auto move = KOKKOS_LAMBDA(const int i) {
        Part &p = d_part[i];
        p.x[0] += dt*p.v[0];
        p.x[1] += dt*p.v[1];
        p.x[2] += dt*p.v[2];
      };
      auto small = KOKKOS_LAMBDA(const int i) {
        d_part[i].flag = 0;
      };
      auto empty = KOKKOS_LAMBDA(const int i) {
        const int m = d_count();
        for (int j = i; j < m; j += concurrency) d_part[d_list[j]].flag = 0;
      };

      // warm up

      Kokkos::parallel_for(Kokkos::RangePolicy<Device>(space,0,n),move);
      space.fence();

      // each timing is the fastest of ntrial, to shed noise from the
      //   difference of two large times
      // mode -1 = base kernel alone, 0-3 = plus one small kernel in the
      //   four ways listed in README

      const int ntrial = 5;
      double tbase = 0.0;
      double textra[4];
      Kokkos::Timer timer;

      for (int mode = -1; mode < 4; mode++) {
        double tmin = 1.0e30;
        for (int trial = 0; trial < ntrial; trial++) {
          timer.reset();
          for (int r = 0; r < nrep; r++) {
            Kokkos::parallel_for(Kokkos::RangePolicy<Device>(space,0,n),move);
            if (mode == 3)
              Kokkos::parallel_for(Kokkos::RangePolicy<Device>(space,0,concurrency),empty);
            else if (mode >= 0) {
              if (mode > 0) space.fence();
              Kokkos::parallel_for(Kokkos::RangePolicy<Device>(space,0,1),small);
            }
            if (mode == 2) Kokkos::deep_copy(space,h_count,d_count);
            space.fence();
          }
          const double t = timer.seconds()/nrep;
          if (t < tmin) tmin = t;
        }
        if (mode < 0) tbase = tmin;
        else textra[mode] = tmin - tbase;
      }

      // particles at which a 0.1 ns/particle saving pays for a fenced launch

      printf("%10d %12.4f %12.3f %12.3f %12.3f %12.3f %14.0f\n",n,
             tbase/n*1.0e9,textra[0]*1.0e6,textra[1]*1.0e6,textra[2]*1.0e6,
             textra[3]*1.0e6,textra[1]/0.1e-9);
    }
  }
  Kokkos::finalize();
  return 0;
}
