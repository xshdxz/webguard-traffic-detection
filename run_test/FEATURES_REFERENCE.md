# 钓鱼网站检测30维特征说明

这30个特征来自 **UCI Machine Learning Repository - Phishing Websites Dataset**

数据集来源: https://archive.ics.uci.edu/ml/datasets/Phishing+Websites

## 特征列表

| 序号 | 特征名称 | 含义说明 | 取值 |
|------|----------|----------|------|
| 1 | having_IP_Address | URL中包含IP地址 | -1(合法), 0(可疑), 1(钓鱼) |
| 2 | URL_Length | URL长度 | -1(<54), 0(54-75), 1(>75) |
| 3 | Shortining_Service | 使用短链接服务 | -1(否), 1(是) |
| 4 | having_At_Symbol | URL中包含@符号 | -1(否), 1(是) |
| 5 | double_slash_redirecting | 路径包含//重定向 | -1(否), 1(是) |
| 6 | Prefix_Suffix | 域名包含-分隔符 | -1(否), 1(是) |
| 7 | having_Sub_Domain | 子域数量 | -1(1个), 0(2个), 1(>2个) |
| 8 | SSLfinal_State | SSL证书状态 | -1(可信), 0(可疑), 1(不可信) |
| 9 | Domain_registeration_length | 域名注册时长 | -1(>1年), 1(<1年) |
| 10 | Favicon | favicon域名是否匹配 | -1(匹配), 1(不匹配) |
| 11 | port | 非标准端口 | -1(否), 1(是) |
| 12 | HTTPS_token | 路径包含https token | -1(否), 1(是) |
| 13 | Request_URL | 请求外部URL数量 | -1(<22%), 0(22-61%), 1(>61%) |
| 14 | URL_of_Anchor | 锚点链接外部比例 | -1(<31%), 0(31-67%), 1(>67%) |
| 15 | Links_in_tags | meta/scripts/links标签内链接比例 | -1(<17%), 0(17-81%), 1(>81%) |
| 16 | SFH | 表单提交地址 | -1(空或同域), 0(可疑), 1(其他域) |
| 17 | Submitting_to_email | 提交到邮件地址 | -1(否), 1(是) |
| 18 | Abnormal_URL | 域名是否在请求URL中 | -1(是), 1(否) |
| 19 | Redirect | 页面重定向次数 | -1(0次), 0(1-4次), 1(>4次) |
| 20 | on_mouseover | 鼠标悬停改变状态栏 | -1(否), 1(是) |
| 21 | RightClick | 禁用右键菜单 | -1(否), 1(是) |
| 22 | popUpWidnow | 弹窗包含输入框 | -1(否), 1(是) |
| 23 | Iframe | 使用iframe | -1(否), 1(是) |
| 24 | age_of_domain | 域名存在时长 | -1(>6个月), 1(<6个月) |
| 25 | DNSRecord | DNS记录存在 | -1(存在), 1(不存在) |
| 26 | web_traffic | 网站流量排名 | -1(前100000), 0(100000-1000000), 1(>1000000) |
| 27 | Page_Rank | Google PageRank | -1(>0.2), 1(<0.2) |
| 28 | Google_Index | 是否被Google索引 | -1(是), 1(否) |
| 29 | Links_pointing_to_page | 指向页面的链接数 | -1(>2), 0(0-2), 1(0) |
| 30 | Statistical_report | 链接被报告为钓鱼 | -1(否), 1(是) |

## 特征编码说明

- **-1**: 合法/安全特征
- **0**: 可疑/中性特征
- **1**: 钓鱼/危险特征

## 如何获取这些特征？

### 简单特征 (可从URL直接提取)
1. IP地址检测 (正则表达式)
2. URL长度计算
3. @符号检测
4. //重定向符号检测
5. 端口检测
6. HTTPS token检测

### 需要网络请求的特征
8. SSL证书验证
9. 域名注册信息查询
24. 域名年龄 (WHOIS)
25. DNS记录查询
26-28. Google相关数据 (PageRank, 索引状态)

### 需要页面爬取的特征
10. favicon域名匹配
13-15. 页面链接分析
16. 表单提交地址
19. 页面重定向
20-22. JavaScript行为检测
23. iframe检测
29. 外部链接分析
30. 黑名单查询

## 参考资料

1. UCI Phishing Websites Dataset: https://archive.ics.uci.edu/ml/datasets/Phishing+Websites
2. 原始论文: "The Phishing Corpus and the Phishing Corpus Browser" by Mohammad, Rami et al.

## 注意事项

当前app.py中的URL特征提取是**简化版本**，部分需要外部API/爬虫的特征使用了默认值0。
如需完整实现，需要：
- WHOIS查询API (域名注册时长)
- SSL证书验证
- 页面爬虫 (分析链接、表单、脚本)
- 第三方安全API (如Google Safe Browsing)
