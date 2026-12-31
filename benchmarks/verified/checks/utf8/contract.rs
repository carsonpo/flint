// Compares the contract of the UTF-8 proof (not the program) with Rust, for all strings of 1 to 6 bytes
// that use 25 values at the limits of the UTF-8 rules.   rustc -O contract.rs && ./contract
fn w(b:&[u8])->usize{match std::str::from_utf8(b){Ok(_)=>b.len(),Err(e)=>e.valid_up_to()}}
// contract 1 and 2, copied from the proof
fn valid(x:&[u8],r:usize)->bool{(0..r).all(|k|{let c=x[k];(c<192||(c>=194&&c<=244))
&&(c<194||(k+2<=r&&x[k+1]>=128&&x[k+1]<=191))
&&(c<224||(k+3<=r&&x[k+2]>=128&&x[k+2]<=191&&(c!=224||x[k+1]>=160)&&(c!=237||x[k+1]<160)))
&&(c<240||(k+4<=r&&x[k+3]>=128&&x[k+3]<=191&&(c!=240||x[k+1]>=144)&&(c!=244||x[k+1]<=143)))
&&(!(c>=128&&c<=191)||(k>=1&&x[k-1]>=128))
&&(!(c>=128&&c<=191&&x[k-1]<=191)||(k>=2&&x[k-2]>=128&&(x[k-2]<=191||x[k-2]>=224)))
&&(!(c>=128&&c<=191&&x[k-1]<=191&&x[k-2]<=191)||(k>=3&&x[k-3]>=240))})}
fn stop(x:&[u8],r:usize)->bool{let n=x.len();if r>=n{return true}let c=x[r];let bad=|i:usize|x[i]<128||x[i]>191;c>=128
&&(!(c>=194&&c<=223)||(r+2>n||bad(r+1)))
&&(!(c>=224&&c<=239)||(r+3>n||bad(r+1)||bad(r+2)||(c==224&&x[r+1]<160)||(c==237&&x[r+1]>=160)))
&&(!(c>=240&&c<=244)||(r+4>n||bad(r+1)||bad(r+2)||bad(r+3)||(c==240&&x[r+1]<144)||(c==244&&x[r+1]>143)))}
fn main(){ // one byte at each side of every boundary; all strings up to 6 bytes; every candidate result
 let a:[u8;25]=[0,0x7f,0x80,0x8f,0x90,0x9f,0xa0,0xbf,0xc0,0xc1,0xc2,0xdf,0xe0,0xe1,0xec,0xed,0xee,0xef,0xf0,0xf1,0xf3,0xf4,0xf5,0xfe,0xff];
 let hs:Vec<_>=(0..25usize).map(|t|std::thread::spawn(move||{let(mut n,mut b)=(0u64,0u64);for l in 1..=6u32{for i in 0..25usize.pow(l-1){let mut x=[0u8;6];x[0]=a[t];let mut j=i;for p in 1..l as usize{x[p]=a[j%25];j/=25}let s=&x[..l as usize];let e=w(s);n+=1;for r in 0..=s.len(){if (valid(s,r)&&stop(s,r))!=(r==e){b+=1;}}}}(n,b)})).collect();
 let(mut n,mut b)=(0,0);for h in hs{let(x,y)=h.join().unwrap();n+=x;b+=y}println!("spec: {n} strings, {b} results where the contract and Rust disagree")}
