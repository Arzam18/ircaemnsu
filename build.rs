fn main() {
    println!("cargo:rerun-if-changed=assets/logo.ico");
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some()
        && std::path::Path::new("assets/logo.ico").exists()
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/logo.ico");
        res.set("ProductName", "ircaemnsu");
        res.set("FileDescription", "ircaemnsu UCI Chess Engine");
        res.compile().expect("Failed to compile Windows resources");
    }
}
