# M0 · Architecture kit integration

The seven independent architectural studies have passed their individual checks. First todo_write, then list_dir product/vendor/arch. Create only product/vendor/arch_sdk.js as a tiny ES module exposing exactly seven named public exports via relative re-exports from the seven files in the adjacent arch/ directory. Each file has a single named export matching its filename without .js. No default, no wrapper functions, no additional code. Use write_file once then inspect_page without arguments to re-test the full gallery from both angles, check errors and the VLM assessment. Give a brief final answer to trigger acceptance.

Public component contract, XZ centered at the base, Y up

* roof(w,d,h) for glazed hip roofs measured to the main ridge
* tower(w,d,h,waist=1,crown=1,dx=0,dz=0,seed=1) for rounded rectangular high rises
* glass(cols=32,rows=72,seed=1) for reflective facades and separate office lighting
* bridge(w,length,rise) along Z
* lattice(rx,rz,h,count=64) for a saddle-shaped steel stadium shell
* membrane() for pneumatic ETFE cushions
* prism(lower,upper,spacing=5,seed=1) for skewed office volumes and cantilevers in absolute coordinates
