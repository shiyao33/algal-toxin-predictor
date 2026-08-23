"""生成系统访问二维码 —— 部署上线后运行一次，把网址变成二维码方便分享

用法：
    pip install "qrcode[pil]"
    python tools/make_qrcode.py https://你的应用地址.streamlit.app

输出：qrcode.png（发给导师/学生，微信扫码即可打开系统）
"""
import sys


def main():
    if len(sys.argv) < 2:
        print("用法: python tools/make_qrcode.py <系统访问网址>")
        print("示例: python tools/make_qrcode.py https://algal-toxin-predictor.streamlit.app")
        sys.exit(1)

    url = sys.argv[1].strip()
    try:
        import qrcode
    except ImportError:
        print("缺少 qrcode 库，请先安装：pip install \"qrcode[pil]\"")
        sys.exit(1)

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0a1e3f", back_color="white")
    out = "qrcode.png"
    img.save(out)
    print(f"二维码已生成：{out}  ->  {url}")


if __name__ == "__main__":
    main()
