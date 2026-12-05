const int H4=H/4;
const int idx=thread_position_in_grid.x;
if(idx>=rows*H4)return;
const int row=idx/H4,col4=idx%H4;
T v0=T(0),v1=T(0),v2=T(0),v3=T(0);
for(int h=0;h<HC;h++) {
  const long off=((long)row*HC+h)*H+(long)col4*4;
  const ushort4 u=*((const device ushort4*)(up+off));
  const ushort4 n=*((const device ushort4*)(normed+off));
  const T p0=T(float(sigtab[u.x])*float(as_type<T>(n.x)));
  const T p1=T(float(sigtab[u.y])*float(as_type<T>(n.y)));
  const T p2=T(float(sigtab[u.z])*float(as_type<T>(n.z)));
  const T p3=T(float(sigtab[u.w])*float(as_type<T>(n.w)));
  v0=h==0 ? p0 : T(float(p0)+float(v0));
  v1=h==0 ? p1 : T(float(p1)+float(v1));
  v2=h==0 ? p2 : T(float(p2)+float(v2));
  v3=h==0 ? p3 : T(float(p3)+float(v3));
}
// MLX mean materializes its reciprocal in the input dtype before multiply.
// The rounding matters for HC=3/5/6/7; FP32 division is a different operation.
const float inv=float(T(1.0f/float(HC)));
const T o0=T(float(v0)*inv),o1=T(float(v1)*inv),o2=T(float(v2)*inv),o3=T(float(v3)*inv);
*((device ushort4*)(out+(long)row*H+(long)col4*4))=ushort4(as_type<ushort>(o0),as_type<ushort>(o1),as_type<ushort>(o2),as_type<ushort>(o3));
