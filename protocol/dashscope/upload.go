package dashscope

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"strings"

	"github.com/cdisesx/gollm/ai"
)

// 编译期确认实现了上传能力。
var _ ai.FileUploader = (*uploader)(nil)

// uploader 百炼临时存储上传。
//
// 两步（这是百炼的约定，不是通用 OSS 流程）：
//  1. GET /api/v1/uploads?action=getPolicy&model=<模型> 拿直传凭证；
//  2. multipart POST 到凭证里的 upload_host，返回 oss://<key>。
//
// 拿到的地址 24~48h 有效，仅用于「供应商来取一次」。
type uploader struct {
	client *Client
}

// NewUploader 构造上传能力。
func NewUploader(c *Client) ai.FileUploader { return &uploader{client: c} }

type uploadPolicy struct {
	Policy              string `json:"policy"`
	Signature           string `json:"signature"`
	UploadDir           string `json:"upload_dir"`
	UploadHost          string `json:"upload_host"`
	OSSAccessKeyID      string `json:"oss_access_key_id"`
	XOSSObjectACL       string `json:"x_oss_object_acl"`
	XOSSForbidOverwrite string `json:"x_oss_forbid_overwrite"`
}

func (u *uploader) Upload(ctx context.Context, model, name string, data []byte) (string, error) {
	if len(data) == 0 {
		return "", &ai.Error{Kind: ai.KindBadContract, Detail: "上传内容为空"}
	}
	if name == "" {
		name = "file.bin"
	}
	// 文件名只保留安全字符：oss key 里出现路径分隔符会把上传目录搞乱。
	name = sanitizeName(name)

	pol, err := u.policy(ctx, model)
	if err != nil {
		return "", err
	}
	key := strings.TrimRight(pol.UploadDir, "/") + "/" + name
	if err := u.put(ctx, pol, key, name, data); err != nil {
		return "", err
	}
	return "oss://" + key, nil
}

func (u *uploader) policy(ctx context.Context, model string) (*uploadPolicy, error) {
	endpoint := u.client.baseURL + "/api/v1/uploads?action=getPolicy&model=" + url.QueryEscape(model)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, &ai.Error{Kind: ai.KindServiceFault, Detail: err.Error()}
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+u.client.apiKey)

	resp, err := u.client.http.Do(req)
	if err != nil {
		return nil, &ai.Error{Kind: ai.KindServiceFault, Detail: truncate(err.Error(), 300)}
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return nil, httpError(resp.StatusCode, raw)
	}
	var out struct {
		Data uploadPolicy `json:"data"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, &ai.Error{Kind: ai.KindBadContract, Detail: "getPolicy 非 JSON: " + truncate(string(raw), 200)}
	}
	if out.Data.UploadHost == "" {
		return nil, &ai.Error{Kind: ai.KindBadContract, Detail: "getPolicy 未返回 upload_host"}
	}
	return &out.Data, nil
}

func (u *uploader) put(ctx context.Context, pol *uploadPolicy, key, name string, data []byte) error {
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	// 顺序敏感：text 域在前，file 必须是最后一个（百炼 OSS 直传约定）。
	for _, f := range [][2]string{
		{"OSSAccessKeyId", pol.OSSAccessKeyID},
		{"policy", pol.Policy},
		{"Signature", pol.Signature},
		{"key", key},
		{"x-oss-object-acl", pol.XOSSObjectACL},
		{"x-oss-forbid-overwrite", pol.XOSSForbidOverwrite},
		{"success_action_status", "200"},
	} {
		if f[1] == "" {
			continue
		}
		if err := w.WriteField(f[0], f[1]); err != nil {
			return &ai.Error{Kind: ai.KindServiceFault, Detail: "写表单失败: " + err.Error()}
		}
	}
	fw, err := w.CreateFormFile("file", name)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: "构造文件域失败: " + err.Error()}
	}
	if _, err := fw.Write(data); err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: "写文件失败: " + err.Error()}
	}
	if err := w.Close(); err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: "关闭表单失败: " + err.Error()}
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, pol.UploadHost, &buf)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: err.Error()}
	}
	req.Header.Set("Content-Type", w.FormDataContentType())

	resp, err := u.client.http.Do(req)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: truncate(err.Error(), 300)}
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return httpError(resp.StatusCode, raw)
	}
	return nil
}

// sanitizeName 只保留字母数字与 . - _，其余换成下划线。
func sanitizeName(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '.', r == '-', r == '_':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	out := b.String()
	if out == "" || strings.HasPrefix(out, ".") {
		out = "f" + out
	}
	return out
}
