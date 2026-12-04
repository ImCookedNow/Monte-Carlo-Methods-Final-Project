# conda 自带的 openssl_activate.sh 在 Windows 上把 SSL_CERT_FILE 设成
# $CONDA_PREFIX/ssl/cacert.pem，少了 Library 一级。文件不存在时，Python 自带的 ssl
# 模块静默忽略，但 huggingface_hub 等库会显式加载并直接报错。这里改回正确的路径。
# 文件名以 zz 开头，保证在 openssl_activate.sh 之后执行。
if [[ -n "${SSL_CERT_FILE:-}" && ! -f "$SSL_CERT_FILE" && -f "$CONDA_PREFIX/Library/ssl/cacert.pem" ]]; then
    export SSL_CERT_FILE="$CONDA_PREFIX/Library/ssl/cacert.pem"
fi
