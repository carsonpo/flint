// Compares the proven UTF-8 function with Rust: all strings of 1 to 4 bytes, and 3 million longer ones.
// Add "@export pub" to simd_utf8_ascii_skip_validate in a copy (k.fl), then:
//   flint build k.fl --emit staticlib -o libk.a && rustc -O -L . program.rs && ./program
#[link(name="k",kind="static")] extern "C" { fn simd_utf8_ascii_skip_validate(p:*const u8,n:u64)->u64; }
fn f(b:&[u8])->usize{unsafe{simd_utf8_ascii_skip_validate(b.as_ptr(),b.len() as u64) as usize}}
fn w(b:&[u8])->usize{match std::str::from_utf8(b){Ok(_)=>b.len(),Err(e)=>e.valid_up_to()}}
fn main(){ let mut bad=0u64; let mut n=0u64;
 for a in 0..=255u8{n+=1; if f(&[a])!=w(&[a]){bad+=1} for b in 0..=255u8{n+=1; if f(&[a,b])!=w(&[a,b]){bad+=1}}}
 let hs:Vec<_>=(0..16u32).map(|t|std::thread::spawn(move||{let mut bad=0u64;let mut ex=None; for a in (t*16)..(t*16+16){for r in 0..1u32<<24{let x=[a as u8,(r>>16) as u8,(r>>8) as u8,r as u8]; if f(&x)!=w(&x){bad+=1;ex=Some(x)}  if r<65536 {let y=[a as u8,(r>>8) as u8,r as u8]; if f(&y)!=w(&y){bad+=1}}}}(bad,ex)})).collect();
 for h in hs{let(b,e)=h.join().unwrap();bad+=b; if let Some(e)=e{println!("{:x?} {} {}",e,f(&e),w(&e))}} n+=(1u64<<32)+(1<<24);
 // long mixed strings, one random byte changed
 let mut s=88172645463325252u64; let mut r=||{s^=s<<13;s^=s>>7;s^=s<<17;s};
 for _ in 0..3_000_000{let mut v=String::new(); for _ in 0..r()%90{ v.push(match r()%8{0=>'é',1=>'漢',2=>'😀',_=>(32+(r()%90) as u8) as char})} let mut b=v.into_bytes(); if !b.is_empty()&&r()%2==0{let i=r() as usize%b.len(); b[i]=r() as u8} n+=1; if f(&b)!=w(&b){bad+=1}}
 println!("{} inputs, {} different from Rust std",n,bad)}
