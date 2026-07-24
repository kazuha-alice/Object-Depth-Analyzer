from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_COLOR_INDEX
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ROW_HEIGHT_RULE
from pathlib import Path
import os, textwrap, re, json, math

OUT = Path("data/AWS_EC2_Windows_GPU_Isaac_Kit_Multiuser_Streaming_Runbook.docx")
IMG = Path("images/image(93).png")

doc = Document()

# Page setup
section = doc.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.65)
section.left_margin = Inches(0.75)
section.right_margin = Inches(0.75)

# Theme fonts
styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos")
styles["Normal"].font.size = Pt(10.2)

for style_name, size, color in [
    ("Title", 26, "17365D"),
    ("Subtitle", 12, "4F6B82"),
    ("Heading 1", 17, "17365D"),
    ("Heading 2", 13.5, "1F4E78"),
    ("Heading 3", 11.5, "2F5597"),
]:
    st = styles[style_name]
    st.font.name = "Aptos Display" if style_name in ("Title", "Heading 1", "Heading 2") else "Aptos"
    st._element.rPr.rFonts.set(qn("w:eastAsia"), st.font.name)
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor.from_string(color)
    if style_name.startswith("Heading"):
        st.font.bold = True
        st.paragraph_format.space_before = Pt(9)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True

# Custom styles
if "Code Block" not in styles:
    code_style = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    code_style.font.name = "Consolas"
    code_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    code_style.font.size = Pt(8.5)
    code_style.font.color.rgb = RGBColor(30, 30, 30)
    code_style.paragraph_format.left_indent = Inches(0.18)
    code_style.paragraph_format.right_indent = Inches(0.18)
    code_style.paragraph_format.space_before = Pt(3)
    code_style.paragraph_format.space_after = Pt(5)
    code_style.paragraph_format.line_spacing = 1.0

if "Small Note" not in styles:
    note_style = styles.add_style("Small Note", WD_STYLE_TYPE.PARAGRAPH)
    note_style.font.name = "Aptos"
    note_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos")
    note_style.font.size = Pt(8.5)
    note_style.font.italic = True
    note_style.font.color.rgb = RGBColor(89, 89, 89)

if "Checklist" not in styles:
    checklist_style = styles.add_style("Checklist", WD_STYLE_TYPE.PARAGRAPH)
    checklist_style.font.name = "Aptos"
    checklist_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos")
    checklist_style.font.size = Pt(10)
    checklist_style.paragraph_format.left_indent = Inches(0.22)
    checklist_style.paragraph_format.first_line_indent = Inches(-0.18)
    checklist_style.paragraph_format.space_after = Pt(2)

# Helpers
def set_cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcPr.append(shd)
    shd.set(qn("w:fill"), fill)

def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement('w:tcBorders')
        tcPr.append(tcBorders)
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        if edge in kwargs:
            tag = 'w:{}'.format(edge)
            element = tcBorders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tcBorders.append(element)
            for key in ["val", "sz", "space", "color"]:
                if key in kwargs[edge]:
                    element.set(qn('w:{}'.format(key)), str(kwargs[edge][key]))

def add_hyperlink(paragraph, text, url, color="0563C1", underline=True):
    part = paragraph.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color")
    c.set(qn("w:val"), color)
    rPr.append(c)
    if underline:
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rPr.append(u)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink

def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = ' PAGE '
    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)

def add_code(text, language=None):
    p = doc.add_paragraph(style="Code Block")
    # shading and border
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F3F6F8")
    pPr.append(shd)
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "12")
    left.set(qn("w:space"), "4")
    left.set(qn("w:color"), "5B9BD5")
    pbdr.append(left)
    pPr.append(pbdr)
    # Preserve line breaks
    lines = text.strip("\n").split("\n")
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        if i != len(lines) - 1:
            run.add_break()
    return p

def add_callout(title, body, kind="info"):
    colors = {
        "info": ("D9EAF7", "1F4E78"),
        "warning": ("FFF2CC", "7F6000"),
        "danger": ("FCE4D6", "9C0006"),
        "success": ("E2F0D9", "375623"),
    }
    fill, text_color = colors.get(kind, colors["info"])
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    set_cell_border(cell, top={"val":"single","sz":"6","color":text_color},
                    bottom={"val":"single","sz":"6","color":text_color},
                    left={"val":"single","sz":"14","color":text_color},
                    right={"val":"single","sz":"6","color":text_color})
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(title)
    r.bold = True
    r.font.color.rgb = RGBColor.from_string(text_color)
    p2 = cell.add_paragraph(body)
    p2.paragraph_format.space_after = Pt(0)
    p2.runs[0].font.color.rgb = RGBColor.from_string(text_color)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table

def add_bullets(items, level=0, checked=False):
    for item in items:
        p = doc.add_paragraph(style="Checklist" if checked else "List Bullet")
        if checked:
            p.add_run("☐ ").bold = True
            p.add_run(item)
        else:
            p.paragraph_format.left_indent = Inches(0.25 + 0.18*level)
            p.add_run(item)
    return

def add_numbered(items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)

def add_table(headers, rows, widths=None, font_size=8.8):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        set_cell_shading(hdr[i], "D9EAF7")
        for r in hdr[i].paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(font_size)
        hdr[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(font_size)
    if widths:
        for row in table.rows:
            for idx, w in enumerate(widths):
                row.cells[idx].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table

# Header/footer
header = section.header
hp = header.paragraphs[0]
hp.text = "AWS EC2 Windows GPU + Isaac Kit Multi-User Streaming Runbook"
hp.style = styles["Small Note"]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer = section.footer
fp = footer.paragraphs[0]
fp.add_run("Deployment runbook — ap-south-1 — July 2026")
add_page_number(fp)

# Cover page
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(48)
r = p.add_run("AWS EC2 Windows GPU\nIsaac Kit / Isaac Sim Multi-User Streaming")
r.bold = True
r.font.name = "Aptos Display"
r.font.size = Pt(28)
r.font.color.rgb = RGBColor(23, 54, 93)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Complete deployment runbook: VPC, subnet, key pair, IAM, S3, EC2 GPU, EBS, NVIDIA driver, Windows firewall, WebRTC, primary controller and spectator streams")
r.font.size = Pt(12.5)
r.font.color.rgb = RGBColor(79, 107, 130)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(18)
r = p.add_run("Target region: Asia Pacific (Mumbai) — ap-south-1\nTarget OS: Windows Server 2022\nTarget instance: g6.2xlarge baseline / g6e.2xlarge recommended for heavier scenes\nDocument date: 14 July 2026")
r.font.size = Pt(10.5)

if IMG.exists():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(IMG), width=Inches(6.9))
    cap = doc.add_paragraph("Figure 1 — Current architecture draft. This runbook replaces S3-based signaling with the Kit WebRTC service and uses S3 only for assets, configuration, logs and backups.", style="Small Note")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_page_break()

# Document control
doc.add_heading("Document purpose and deployment model", level=1)
doc.add_paragraph(
    "This runbook deploys one Windows GPU EC2 instance that runs one Isaac Kit/Isaac Sim application. "
    "One client is the primary controller and up to four additional clients are spectators. All clients see the same application framebuffer. "
    "This is not five isolated simulation instances."
)
add_callout(
    "Architecture correction",
    "Do not use Amazon S3 for WebRTC ICE candidates, live channels, session IDs or real-time signaling. "
    "Use the Kit WebRTC streaming service on the EC2 instance, and use an authenticated application backend when role-based session allocation is required. "
    "S3 remains appropriate for USD assets, packages, configuration, logs, captures, reports and backups.",
    "warning"
)

doc.add_heading("Recommended final topology", level=2)
add_bullets([
    "React/TypeScript dashboard: authentication, user role and UI.",
    "EC2 Windows GPU worker: Isaac Kit 110.1.1 or Isaac Sim 6.0.0.",
    "Primary WebRTC stream: TCP 49100 and UDP 47998.",
    "Four spectator streams: TCP 49200–49203 and UDP 48000–48003.",
    "Kit browser stream discovery UI/API: TCP 8011 for testing; place it behind HTTPS/TLS for production.",
    "S3 bucket: assets, packages, logs, screenshots, configuration snapshots and exported results.",
    "Elastic IP: fixed public endpoint for the EC2 network interface.",
    "EBS: persistent Windows/Kit/application storage. Do not rely on local instance-store NVMe for persistent data."
])

doc.add_heading("Hardware decision", level=2)
add_table(
    ["Option", "GPU / memory", "CPU / RAM", "Use case", "Decision"],
    [
        ["g6.2xlarge", "1 × NVIDIA L4, 22 GiB reported GPU memory", "8 vCPU, 32 GiB RAM", "Cost-conscious baseline, one 1080p stream plus light spectators, moderate scenes", "Works, but system RAM is only at Isaac Sim minimum/good boundary"],
        ["g6e.2xlarge", "1 × NVIDIA L40S-class GPU, substantially more VRAM", "8 vCPU, 64 GiB-class configuration depending on current offering", "Heavier USD scenes, RTX sensors, higher reliability under load", "Preferred for production if budget permits"],
    ],
    widths=[1.05, 1.45, 1.35, 2.45, 1.6],
    font_size=8.2
)
doc.add_paragraph(
    "AWS currently lists G6 in ap-south-1. NVIDIA’s Isaac Sim 6 AWS deployment guide recommends g6e.2xlarge or g7e.8xlarge. "
    "The g6.2xlarge remains a practical baseline because it has one NVIDIA L4 and enough VRAM for many scenes, but its 32 GiB system RAM is below NVIDIA’s 64 GiB “good” recommendation for Isaac Sim 6. [1][2][3]"
)

doc.add_heading("Deployment checklist", level=2)
add_bullets([
    "AWS account has permission to create VPC, EC2, IAM, S3, EBS and Elastic IP resources.",
    "On-Demand G/VT vCPU quota is at least 8 vCPUs in ap-south-1.",
    "Client public IPv4 addresses or company CIDR ranges are known.",
    "A unique S3 bucket name has been selected.",
    "A secure location exists for the EC2 .pem private key.",
    "The Isaac Sim/Kit package and application files are available locally or in S3.",
    "A decision is made between g6.2xlarge and g6e.2xlarge.",
], checked=True)

doc.add_heading("Contents", level=1)
contents = [
    "1. Validate quotas and regional capacity",
    "2. Create the VPC and public subnet",
    "3. Create the security group",
    "4. Create the EC2 key pair",
    "5. Create the IAM role and instance profile",
    "6. Create and secure the S3 bucket",
    "7. Launch the Windows GPU EC2 instance",
    "8. Allocate and associate an Elastic IP",
    "9. Connect through RDP and prepare Windows",
    "10. Install and validate the NVIDIA gaming/GRID driver",
    "11. Configure EBS and application storage",
    "12. Install Isaac Sim 6 or deploy the custom Kit 110.1.1 application",
    "13. Configure primary and spectator WebRTC streams",
    "14. Configure the browser streaming service",
    "15. Configure Windows Firewall",
    "16. Start, validate and monitor the stream",
    "17. Dashboard integration guidance",
    "18. Hardening, backup and production controls",
    "19. Troubleshooting",
    "20. Shutdown, cleanup and cost control",
    "Appendix A. Command reference",
    "Appendix B. Example multi-user Kit configuration",
    "Appendix C. Official references",
]
for line in contents:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    p.add_run(line)

# 1 Quotas
doc.add_heading("1. Validate quotas and regional capacity", level=1)
doc.add_paragraph(
    "GPU instances commonly fail to launch because the account’s On-Demand G and VT quota is zero or below the requested vCPU count. "
    "g6.2xlarge requires 8 vCPUs. Check the quota before building the rest of the stack. AWS allows quota increase requests through Service Quotas. [4]"
)
add_numbered([
    "Open AWS Console → Service Quotas.",
    "Choose AWS services → Amazon Elastic Compute Cloud (Amazon EC2).",
    "Select region Asia Pacific (Mumbai), ap-south-1.",
    "Search for “Running On-Demand G and VT instances”.",
    "Confirm the applied quota is at least 8 vCPUs for one g6.2xlarge. Request 16 or 32 if you expect temporary replacement instances or multiple workers.",
    "In EC2 → Instance types, verify g6.2xlarge or g6e.2xlarge is offered in the selected Availability Zone. Regional support does not guarantee immediate capacity in every AZ."
])
add_code(r'''# Local AWS CLI checks
aws configure set region ap-south-1

aws service-quotas list-service-quotas ^
  --service-code ec2 ^
  --query "Quotas[?contains(QuotaName, 'On-Demand G and VT')].[QuotaName,Value,QuotaCode]" ^
  --output table

aws ec2 describe-instance-type-offerings ^
  --location-type availability-zone ^
  --filters Name=instance-type,Values=g6.2xlarge ^
  --region ap-south-1 ^
  --query "InstanceTypeOfferings[].Location" ^
  --output table''')
add_callout(
    "Capacity failure",
    "If EC2 reports InsufficientInstanceCapacity, retry another Availability Zone in ap-south-1. Do not hard-code ap-south-1a unless it actually offers capacity for the chosen type.",
    "warning"
)

# 2 VPC
doc.add_heading("2. Create the VPC and public subnet", level=1)
doc.add_paragraph(
    "Create a non-default VPC so the network is explicit and reproducible. A public subnet requires an Internet Gateway and a route table entry for 0.0.0.0/0. "
    "The instance also needs a public IPv4 address or Elastic IP. [5][6]"
)
doc.add_heading("2.1 Console configuration", level=2)
add_numbered([
    "Open VPC Console → Your VPCs → Create VPC.",
    "Select “VPC and more”.",
    "Name prefix: isaac-stream.",
    "IPv4 CIDR: 10.20.0.0/16.",
    "Number of Availability Zones: 1 for the initial deployment. Select an AZ that offers the chosen GPU instance.",
    "Public subnets: 1. Private subnets: 0 for this direct-stream design.",
    "Public subnet CIDR: 10.20.10.0/24.",
    "NAT gateways: None.",
    "VPC endpoints: None initially.",
    "DNS hostnames and DNS resolution: Enabled.",
    "Create the VPC.",
    "Verify the generated public route table contains 0.0.0.0/0 → Internet Gateway.",
])
add_table(
    ["Resource", "Recommended value"],
    [
        ["VPC", "isaac-stream-vpc — 10.20.0.0/16"],
        ["Public subnet", "isaac-stream-public-a — 10.20.10.0/24"],
        ["Internet Gateway", "isaac-stream-igw"],
        ["Route table", "Local VPC route + 0.0.0.0/0 → Internet Gateway"],
        ["Public IPv4", "Use an Elastic IP associated with the EC2 primary network interface"],
    ],
    widths=[1.8, 5.3]
)

doc.add_heading("2.2 AWS CLI equivalent", level=2)
add_code(r'''# Run from a trusted local administrator workstation.
# Replace the Availability Zone after checking GPU type offerings.

set AWS_REGION=ap-south-1
set AZ=ap-south-1a

for /f "delims=" %i in ('aws ec2 create-vpc --cidr-block 10.20.0.0/16 --region %AWS_REGION% --query Vpc.VpcId --output text') do set VPC_ID=%i
aws ec2 create-tags --resources %VPC_ID% --tags Key=Name,Value=isaac-stream-vpc --region %AWS_REGION%
aws ec2 modify-vpc-attribute --vpc-id %VPC_ID% --enable-dns-support Value=true --region %AWS_REGION%
aws ec2 modify-vpc-attribute --vpc-id %VPC_ID% --enable-dns-hostnames Value=true --region %AWS_REGION%

for /f "delims=" %i in ('aws ec2 create-subnet --vpc-id %VPC_ID% --cidr-block 10.20.10.0/24 --availability-zone %AZ% --region %AWS_REGION% --query Subnet.SubnetId --output text') do set SUBNET_ID=%i
aws ec2 create-tags --resources %SUBNET_ID% --tags Key=Name,Value=isaac-stream-public-a --region %AWS_REGION%

for /f "delims=" %i in ('aws ec2 create-internet-gateway --region %AWS_REGION% --query InternetGateway.InternetGatewayId --output text') do set IGW_ID=%i
aws ec2 create-tags --resources %IGW_ID% --tags Key=Name,Value=isaac-stream-igw --region %AWS_REGION%
aws ec2 attach-internet-gateway --internet-gateway-id %IGW_ID% --vpc-id %VPC_ID% --region %AWS_REGION%

for /f "delims=" %i in ('aws ec2 create-route-table --vpc-id %VPC_ID% --region %AWS_REGION% --query RouteTable.RouteTableId --output text') do set RT_ID=%i
aws ec2 create-tags --resources %RT_ID% --tags Key=Name,Value=isaac-stream-public-rt --region %AWS_REGION%
aws ec2 create-route --route-table-id %RT_ID% --destination-cidr-block 0.0.0.0/0 --gateway-id %IGW_ID% --region %AWS_REGION%
aws ec2 associate-route-table --route-table-id %RT_ID% --subnet-id %SUBNET_ID% --region %AWS_REGION%

echo VPC_ID=%VPC_ID%
echo SUBNET_ID=%SUBNET_ID%
echo IGW_ID=%IGW_ID%
echo RT_ID=%RT_ID%''')
doc.add_paragraph(
    "The command block is written for Windows Command Prompt. In PowerShell, use variables such as "
    "$VpcId = (aws ec2 create-vpc ... | ConvertFrom-Json).Vpc.VpcId instead of CMD for /f syntax.",
    style="Small Note"
)

# 3 SG
doc.add_heading("3. Create the security group", level=1)
doc.add_paragraph(
    "A security group is the AWS network firewall attached to the EC2 network interface. Restrict all administrative and streaming ports to known client public IP addresses or corporate CIDR blocks. "
    "Do not use 0.0.0.0/0 for WebRTC or RDP in production. NVIDIA states that direct streaming endpoints do not provide authentication or encryption by themselves. [2][7]"
)
doc.add_heading("3.1 Inbound rules", level=2)
add_table(
    ["Purpose", "Protocol", "Port", "Source"],
    [
        ["RDP administration", "TCP", "3389", "Your administrator public IP/32"],
        ["Primary WebRTC signaling", "TCP", "49100", "Approved user IPs/CIDRs"],
        ["Primary WebRTC media", "UDP", "47998", "Approved user IPs/CIDRs"],
        ["Spectator signaling", "TCP", "49200–49203", "Approved spectator IPs/CIDRs"],
        ["Spectator media", "UDP", "48000–48003", "Approved spectator IPs/CIDRs"],
        ["Kit web stream UI/API", "TCP", "8011", "Approved user IPs/CIDRs; test only unless HTTPS is configured"],
        ["HTTPS reverse proxy", "TCP", "443", "Required user networks, when production proxy is deployed"],
        ["Amazon DCV, optional", "TCP", "8443", "Administrator IP/32"],
    ],
    widths=[1.65, 0.7, 1.05, 3.8],
    font_size=8.4
)
add_callout(
    "Do not open a broad 47998–49203 range for both protocols",
    "Create protocol-specific rules. Opening the full cross-range exposes unnecessary ports and makes the diagram and deployment harder to audit.",
    "danger"
)
doc.add_heading("3.2 Outbound rules", level=2)
doc.add_paragraph(
    "Keep the default outbound allow rule during installation so Windows Update, NVIDIA driver retrieval, S3, Isaac Sim assets and HTTPS dependencies work. "
    "For a hardened deployment, replace it later with controlled outbound TCP 443 and required AWS service endpoints."
)

doc.add_heading("3.3 Security group CLI example", level=2)
add_code(r'''# Replace VPC_ID and CLIENT_CIDR.
set CLIENT_CIDR=203.0.113.10/32

for /f "delims=" %i in ('aws ec2 create-security-group --group-name isaac-stream-sg --description "Isaac Kit WebRTC streaming" --vpc-id %VPC_ID% --region ap-south-1 --query GroupId --output text') do set SG_ID=%i

aws ec2 authorize-security-group-ingress --group-id %SG_ID% --protocol tcp --port 3389 --cidr %CLIENT_CIDR% --region ap-south-1
aws ec2 authorize-security-group-ingress --group-id %SG_ID% --protocol tcp --port 49100 --cidr %CLIENT_CIDR% --region ap-south-1
aws ec2 authorize-security-group-ingress --group-id %SG_ID% --protocol udp --port 47998 --cidr %CLIENT_CIDR% --region ap-south-1
aws ec2 authorize-security-group-ingress --group-id %SG_ID% --protocol tcp --port 49200-49203 --cidr %CLIENT_CIDR% --region ap-south-1
aws ec2 authorize-security-group-ingress --group-id %SG_ID% --protocol udp --port 48000-48003 --cidr %CLIENT_CIDR% --region ap-south-1
aws ec2 authorize-security-group-ingress --group-id %SG_ID% --protocol tcp --port 8011 --cidr %CLIENT_CIDR% --region ap-south-1

echo SG_ID=%SG_ID%''')

# 4 key pair
doc.add_heading("4. Create the EC2 key pair", level=1)
doc.add_paragraph(
    "For Windows EC2, the private key is used to decrypt the generated Administrator password. AWS does not retain the private key. "
    "Losing it can make password retrieval difficult. [8]"
)
add_numbered([
    "Open EC2 Console → Network & Security → Key pairs → Create key pair.",
    "Name: isaac-stream-windows.",
    "Key pair type: RSA.",
    "Private key file format: .pem.",
    "Create key pair and immediately move the downloaded file into an encrypted password vault or secure administrator folder.",
    "Do not email the .pem file, place it in S3, or commit it to Git."
])
add_code(r'''# CLI option. This writes the private key only once.
aws ec2 create-key-pair ^
  --key-name isaac-stream-windows ^
  --key-type rsa ^
  --key-format pem ^
  --region ap-south-1 ^
  --query KeyMaterial ^
  --output text > isaac-stream-windows.pem''')
add_callout(
    "Private-key handling",
    "Treat the .pem file as an administrator credential. Create a second recovery administration method such as AWS Systems Manager after the initial deployment.",
    "warning"
)

# 5 IAM
doc.add_heading("5. Create the IAM role and instance profile", level=1)
doc.add_paragraph(
    "Use an EC2 IAM role instead of storing AWS access keys on the Windows server. The role should grant access only to the application bucket and read-only access to the AWS NVIDIA gaming-driver bucket."
)
add_numbered([
    "Open IAM Console → Roles → Create role.",
    "Trusted entity type: AWS service.",
    "Use case: EC2.",
    "Create a customer-managed policy using the JSON below.",
    "Replace YOUR_BUCKET_NAME with the final globally unique S3 bucket name.",
    "Attach the policy to the role.",
    "Role name: isaac-stream-ec2-role.",
    "During EC2 launch, select this role under Advanced details → IAM instance profile."
])
add_code(r'''{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListApplicationBucket",
      "Effect": "Allow",
      "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
      "Resource": "arn:aws:s3:::YOUR_BUCKET_NAME"
    },
    {
      "Sid": "ReadWriteApplicationObjects",
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject",
        "s3:DeleteObject",
        "s3:AbortMultipartUpload"
      ],
      "Resource": "arn:aws:s3:::YOUR_BUCKET_NAME/*"
    },
    {
      "Sid": "ListAwsNvidiaGamingDrivers",
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::nvidia-gaming",
      "Condition": {
        "StringLike": {
          "s3:prefix": ["windows/*"]
        }
      }
    },
    {
      "Sid": "ReadAwsNvidiaGamingDrivers",
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::nvidia-gaming/windows/*"
    }
  ]
}''')
add_callout(
    "Least privilege",
    "Do not attach AdministratorAccess or AmazonS3FullAccess to the EC2 instance. The application does not need account-wide administration rights.",
    "danger"
)

# 6 S3
doc.add_heading("6. Create and secure the S3 bucket", level=1)
doc.add_paragraph(
    "S3 stores durable objects. It is not the WebRTC signaling service. Use it for packages, USD files, configuration, logs, captures and backups. "
    "Bucket names are globally unique. [9]"
)
doc.add_heading("6.1 Recommended bucket layout", level=2)
add_code(r'''s3://YOUR_BUCKET_NAME/
├── packages/
│   ├── isaac-sim/
│   └── kit110/
├── apps/
├── usd/
├── configs/
├── logs/
├── captures/
├── reports/
└── backups/''')
doc.add_heading("6.2 Console settings", level=2)
add_numbered([
    "Open S3 Console → Create bucket.",
    "Bucket name example: falkor-isaac-stream-ap-south-1-ACCOUNTID.",
    "Region: ap-south-1.",
    "Object Ownership: Bucket owner enforced.",
    "Block Public Access: Keep all four options enabled.",
    "Bucket Versioning: Enable for configuration and application recovery.",
    "Default encryption: SSE-S3 is acceptable; use SSE-KMS when your security policy requires key control.",
    "Create the bucket.",
    "Optionally add a lifecycle rule to move old logs/captures to lower-cost storage and expire temporary files."
])
doc.add_heading("6.3 AWS CLI commands", level=2)
add_code(r'''# Run from local Windows after installing/configuring AWS CLI.
set BUCKET=falkor-isaac-stream-ap-south-1-REPLACE_WITH_ACCOUNT_ID

aws s3 mb s3://%BUCKET% --region ap-south-1

aws s3api put-public-access-block ^
  --bucket %BUCKET% ^
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

aws s3api put-bucket-encryption ^
  --bucket %BUCKET% ^
  --server-side-encryption-configuration "{\"Rules\":[{\"ApplyServerSideEncryptionByDefault\":{\"SSEAlgorithm\":\"AES256\"},\"BucketKeyEnabled\":true}]}"

aws s3api put-bucket-versioning ^
  --bucket %BUCKET% ^
  --versioning-configuration Status=Enabled

aws s3 cp NUL s3://%BUCKET%/packages/.keep
aws s3 cp NUL s3://%BUCKET%/usd/.keep
aws s3 cp NUL s3://%BUCKET%/configs/.keep
aws s3 cp NUL s3://%BUCKET%/logs/.keep
aws s3 cp NUL s3://%BUCKET%/captures/.keep''')
doc.add_paragraph(
    "On Windows, creating empty “folders” with NUL is optional. S3 uses object prefixes rather than real directories.",
    style="Small Note"
)
doc.add_heading("6.4 Upload application files", level=2)
add_code(r'''# Upload a local Kit application package
aws s3 sync "D:\10-04-2026\omniverse\kit110" s3://%BUCKET%/packages/kit110/ --region ap-south-1

# Upload USD assets
aws s3 sync "D:\Autonomous Factory 4\assets" s3://%BUCKET%/usd/autonomous-factory-4/ --region ap-south-1

# Download on EC2 later
aws s3 sync s3://%BUCKET%/packages/kit110/ "D:\Kit110" --region ap-south-1''')

# 7 Launch EC2
doc.add_heading("7. Launch the Windows GPU EC2 instance", level=1)
doc.add_heading("7.1 AMI choice", level=2)
doc.add_paragraph(
    "Two valid deployment paths exist:"
)
add_table(
    ["Path", "AMI", "Driver/Isaac software", "When to use"],
    [
        ["Manual build", "Microsoft Windows Server 2022 Base", "Install NVIDIA gaming/GRID driver and Isaac Sim/Kit yourself", "Best when you need exact control and your custom Kit 110.1.1 package"],
        ["NVIDIA Marketplace workstation", "NVIDIA Isaac Sim Development Workstation (Windows)", "Preconfigured workflow may include Isaac environment and DCV", "Fastest supported Isaac Sim setup; verify Marketplace cost and current instance recommendations"],
    ],
    widths=[1.1, 2.0, 2.7, 2.0],
    font_size=8.2
)
doc.add_paragraph(
    "This runbook continues with the manual Windows Server 2022 path because it covers the full driver and package setup requested. "
    "NVIDIA’s AWS guide also documents the Marketplace workstation path. [2]"
)

doc.add_heading("7.2 Launch settings", level=2)
add_numbered([
    "Open EC2 Console → Instances → Launch instances.",
    "Name: isaac-kit-stream-01.",
    "AMI: Microsoft Windows Server 2022 Base, 64-bit x86.",
    "Instance type: g6.2xlarge baseline. Select g6e.2xlarge for larger scenes or heavier RTX workloads.",
    "Key pair: isaac-stream-windows.",
    "Network: isaac-stream-vpc.",
    "Subnet: the public subnet in an AZ that offers the GPU type.",
    "Auto-assign public IP: Disable when you will associate an Elastic IP immediately.",
    "Firewall: Select existing security group → isaac-stream-sg.",
    "Storage: root EBS gp3, 120–200 GiB. Add a second gp3 EBS data volume of 500 GiB or more for Kit, USD assets, caches and logs.",
    "For the data EBS volume, use gp3; start with 3,000 IOPS and 125 MiB/s, then increase only when measurements justify it.",
    "Advanced details → IAM instance profile: isaac-stream-ec2-role.",
    "Enable termination protection for a manually configured production instance.",
    "Launch the instance."
])
add_callout(
    "Storage warning",
    "g6.2xlarge includes local NVMe instance-store storage, but that storage is ephemeral. Data can disappear when the instance is stopped, terminated or moved. Keep installation state and valuable assets on EBS or S3.",
    "warning"
)
doc.add_paragraph(
    "AWS lists g6.2xlarge as 8 vCPUs, 32 GiB RAM, one NVIDIA L4 and a 450 GB local NVMe instance store. The GPU reports approximately 22 GiB usable memory in the EC2 specification table. [3]"
)

# 8 EIP
doc.add_heading("8. Allocate and associate an Elastic IP", level=1)
doc.add_paragraph(
    "A fixed public IP prevents the WebRTC endpoint from changing after instance stop/start. Allocate an Elastic IP and associate it with the instance’s primary network interface. [10]"
)
add_numbered([
    "EC2 Console → Network & Security → Elastic IP addresses.",
    "Allocate Elastic IP address.",
    "Select the new address → Actions → Associate Elastic IP address.",
    "Resource type: Instance.",
    "Select isaac-kit-stream-01 and its primary private IPv4 address.",
    "Associate.",
    "Record the Elastic IP. This value is the publicIp/publicEndpointAddress used in the Kit streaming configuration."
])
add_code(r'''# CLI
for /f "delims=" %i in ('aws ec2 allocate-address --domain vpc --region ap-south-1 --query AllocationId --output text') do set EIP_ALLOC_ID=%i

aws ec2 associate-address ^
  --instance-id REPLACE_INSTANCE_ID ^
  --allocation-id %EIP_ALLOC_ID% ^
  --region ap-south-1

aws ec2 describe-addresses ^
  --allocation-ids %EIP_ALLOC_ID% ^
  --region ap-south-1 ^
  --query "Addresses[0].[PublicIp,AssociationId]" ^
  --output table''')
add_callout(
    "Public IPv4 cost control",
    "AWS charges for public IPv4 addresses under current pricing policy. Release unused Elastic IPs and stop unused GPU instances.",
    "info"
)

# 9 RDP/Windows prep
doc.add_heading("9. Connect through RDP and prepare Windows", level=1)
doc.add_heading("9.1 Retrieve the Windows password", level=2)
add_numbered([
    "Wait until the instance status checks show 2/2 checks passed.",
    "Select the instance → Connect → RDP client.",
    "Choose Get password.",
    "Upload the isaac-stream-windows.pem private key.",
    "Decrypt password.",
    "Download the RDP file or open Remote Desktop Connection using the Elastic IP.",
    "Username: Administrator.",
    "After login, change the Administrator password and store it in a password manager."
])

doc.add_heading("9.2 Base Windows preparation", level=2)
add_code(r'''# Open 64-bit Windows PowerShell as Administrator.

# Set the high-performance power plan.
powercfg.exe /setactive SCHEME_MIN

# Confirm OS and hardware.
Get-ComputerInfo | Select-Object WindowsProductName, WindowsVersion, OsBuildNumber
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer, Model, TotalPhysicalMemory
Get-NetIPConfiguration

# Install Windows updates from Settings, then reboot.
Restart-Computer''')
doc.add_paragraph(
    "Use Windows Update before installing the GPU driver. Reconnect by RDP after the reboot."
)

doc.add_heading("9.3 Install AWS CLI v2", level=2)
doc.add_paragraph(
    "AWS documents the 64-bit MSI installer and msiexec command for Windows. [11]"
)
add_code(r'''# Run in elevated Command Prompt or PowerShell.
msiexec.exe /i https://awscli.amazonaws.com/AWSCLIV2.msi /qn

# Open a new terminal after installation.
aws --version
aws sts get-caller-identity
aws configure get region

# The EC2 IAM role should provide credentials automatically.
# Do not run aws configure with permanent access keys on the server.''')

doc.add_heading("9.4 Verify instance-role access", level=2)
add_code(r'''# Replace the bucket.
$Bucket = "YOUR_BUCKET_NAME"

aws sts get-caller-identity
aws s3 ls "s3://$Bucket/" --region ap-south-1
aws s3 ls s3://nvidia-gaming/windows/latest/ --region us-east-1''')

# 10 Driver
doc.add_heading("10. Install and validate the NVIDIA gaming/GRID driver", level=1)
doc.add_paragraph(
    "G6 uses an NVIDIA L4 GPU. AWS supports gaming and GRID drivers for G6. For an interactive RTX/Omniverse workload on Windows, use the AWS-provided gaming driver unless your organization has a different licensed driver policy. "
    "AWS distributes these drivers from the nvidia-gaming S3 bucket and requires driver registration plus a GridSwCert certificate. [12]"
)
add_callout(
    "Driver branch note",
    "Isaac Sim 6 was tested by NVIDIA with Windows driver 581.42. AWS may publish a newer gaming driver. Start with the current AWS-provided driver. If a reproducible regression appears, test a compatible earlier AWS driver branch rather than installing an arbitrary GeForce desktop driver.",
    "info"
)

doc.add_heading("10.1 Download the current AWS Windows gaming driver", level=2)
add_code(r'''# Elevated 64-bit PowerShell.
$DriverDir = "C:\NVIDIA"
New-Item -ItemType Directory -Force -Path $DriverDir | Out-Null

aws s3 sync s3://nvidia-gaming/windows/latest/ $DriverDir --region us-east-1

Get-ChildItem $DriverDir -Recurse |
    Sort-Object LastWriteTime -Descending |
    Select-Object FullName, Length, LastWriteTime''')
doc.add_paragraph(
    "If the AWS CLI reports AccessDenied, confirm the EC2 role includes s3:ListBucket and s3:GetObject for the nvidia-gaming/windows prefix."
)

doc.add_heading("10.2 Run the installer", level=2)
add_code(r'''# Find the newest executable and launch it.
$DriverInstaller = Get-ChildItem "C:\NVIDIA" -Recurse -Filter "*.exe" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

$DriverInstaller.FullName
Start-Process -FilePath $DriverInstaller.FullName -Wait''')
add_bullets([
    "Choose the driver matching Windows Server 2022 when multiple installers are present.",
    "Accept the license.",
    "Use the clean/custom installation option when offered.",
    "Complete installation and reboot when requested."
])

doc.add_heading("10.3 Register the gaming driver", level=2)
add_code(r'''# Run in 64-bit PowerShell as Administrator.
New-Item -Path "HKLM:\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global" -Force | Out-Null

New-ItemProperty `
  -Path "HKLM:\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global" `
  -Name "vGamingMarketplace" `
  -PropertyType DWord `
  -Value 2 `
  -Force''')

doc.add_heading("10.4 Install the driver certificate", level=2)
doc.add_paragraph(
    "AWS currently specifies the following certificate for Windows gaming driver version 591.59 or later. Use the certificate branch that matches the installed driver version. [12]"
)
add_code(r'''# For driver version 591.59 or later:
Invoke-WebRequest `
  -Uri "https://nvidia-gaming.s3.amazonaws.com/GridSwCert-Archive/GridSwCert_2026_03_02.cert" `
  -OutFile "$Env:PUBLIC\Documents\GridSwCert.txt"

Test-Path "$Env:PUBLIC\Documents\GridSwCert.txt"
Restart-Computer''')

doc.add_heading("10.5 Validate the GPU after reboot", level=2)
add_code(r'''# Preferred path when installed:
& "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"

# If the command is not found, locate it:
$Smi = Get-ChildItem -Path C:\ -Recurse -Filter "nvidia-smi.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1
$Smi.FullName
& $Smi.FullName

# Compact validation:
& $Smi.FullName --query-gpu=name,driver_version,memory.total,utilization.gpu --format=csv

# Full license/driver report:
& $Smi.FullName -q | Out-File C:\NVIDIA\nvidia-smi-report.txt''')
add_bullets([
    "Expected GPU name includes NVIDIA L4 for g6.2xlarge.",
    "Device Manager → Display adapters must show the NVIDIA GPU without a warning icon.",
    "nvidia-smi must report a driver version and GPU memory.",
    "Do not continue to Isaac Sim if the driver is missing or Device Manager reports Code 43."
], checked=True)

# 11 EBS
doc.add_heading("11. Configure EBS and application storage", level=1)
doc.add_paragraph(
    "Use a separate persistent EBS data volume for Kit, Isaac Sim, USD assets, caches and logs. EBS volumes must be in the same Availability Zone as the EC2 instance. [13]"
)
doc.add_heading("11.1 Initialize the new EBS volume as D:", level=2)
add_callout(
    "Identify the correct disk",
    "Do not initialize every RAW disk automatically. G6 can expose an ephemeral instance-store NVMe disk. Identify the new EBS disk by size and AWS volume mapping before formatting.",
    "danger"
)
add_code(r'''# Elevated PowerShell.
Get-Disk | Format-Table Number, FriendlyName, SerialNumber, PartitionStyle, Size, OperationalStatus
Get-PhysicalDisk | Format-Table FriendlyName, SerialNumber, MediaType, Size

# Replace 1 with the verified EBS disk number.
$DiskNumber = 1

Initialize-Disk -Number $DiskNumber -PartitionStyle GPT
New-Partition -DiskNumber $DiskNumber -UseMaximumSize -DriveLetter D
Format-Volume -DriveLetter D -FileSystem NTFS -NewFileSystemLabel "IsaacData" -Confirm:$false

New-Item -ItemType Directory -Force -Path D:\IsaacSim,D:\Kit110,D:\Assets,D:\Logs,D:\Cache | Out-Null
Get-Volume -DriveLetter D''')

doc.add_heading("11.2 Download application data from S3", level=2)
add_code(r'''$Bucket = "YOUR_BUCKET_NAME"

aws s3 sync "s3://$Bucket/packages/kit110/" "D:\Kit110" --region ap-south-1
aws s3 sync "s3://$Bucket/usd/" "D:\Assets" --region ap-south-1
aws s3 sync "s3://$Bucket/configs/" "D:\Configs" --region ap-south-1''')

# 12 install
doc.add_heading("12. Install Isaac Sim 6 or deploy the custom Kit 110.1.1 application", level=1)
doc.add_heading("12.1 Option A — Isaac Sim 6.0.0 standalone", level=2)
doc.add_paragraph(
    "NVIDIA provides a Windows standalone package. The supported Windows workflow is to extract the package, run post_install.bat, warm the shader cache, and launch the streaming application. [1][14][15]"
)
add_numbered([
    "Download the Windows x86_64 Isaac Sim 6.0.0 package from the official NVIDIA Isaac Sim download page.",
    "Copy the ZIP to D:\\Downloads or retrieve it from your private S3 packages prefix.",
    "Extract to D:\\IsaacSim.",
    "Run post_install.bat once.",
    "Run warmup.bat. The first warm-up can take 15 minutes or more.",
    "Run isaac-sim.compatibility_check.bat and resolve any red result before production use."
])
add_code(r'''# Command Prompt as Administrator
mkdir D:\IsaacSim
tar -xf "D:\Downloads\isaac-sim-standalone-6.0.0-windows-x86_64.zip" -C D:\IsaacSim

cd /d D:\IsaacSim
post_install.bat
warmup.bat
isaac-sim.compatibility_check.bat''')

doc.add_heading("12.2 Primary-only streaming validation", level=3)
add_code(r'''cd /d D:\IsaacSim

isaac-sim.streaming.bat ^
  --/app/livestream/publicEndpointAddress=REPLACE_ELASTIC_IP ^
  --/app/livestream/port=49100''')
doc.add_paragraph(
    "Wait for the final load message before connecting. The required primary ports are TCP 49100 and UDP 47998. [2][15]"
)

doc.add_heading("12.3 Option B — Custom Kit 110.1.1 application", level=2)
doc.add_paragraph(
    "For the custom factory application, deploy the Kit runtime and application bundle to D:\\Kit110. Confirm the application’s .kit file enables the required livestream extensions. "
    "Do not assume the stock Kit runtime creates streams unless the dependencies and settings are present."
)
add_code(r'''# Example package download
$Bucket = "YOUR_BUCKET_NAME"
aws s3 sync "s3://$Bucket/packages/kit110/" "D:\Kit110" --region ap-south-1

# Example launch shape — replace with the real .kit application path.
cd /d D:\Kit110
kit.exe "D:\Kit110\apps\YOUR_FACTORY_APP.kit"''')

# 13 stream config
doc.add_heading("13. Configure primary and spectator WebRTC streams", level=1)
doc.add_paragraph(
    "The current Kit livestream application extension supports one primary stream plus optional spectator streams. "
    "Each stream requires unique TCP signaling and UDP media ports. All application streams receive the same framebuffer. [16]"
)
doc.add_heading("13.1 Port assignment", level=2)
add_table(
    ["User", "Role", "TCP signaling", "UDP media", "Input"],
    [
        ["User 1", "Primary controller", "49100", "47998", "Enabled"],
        ["User 2", "Spectator 0", "49200", "48000", "View-only"],
        ["User 3", "Spectator 1", "49201", "48001", "View-only"],
        ["User 4", "Spectator 2", "49202", "48002", "View-only"],
        ["User 5", "Spectator 3", "49203", "48003", "View-only"],
    ],
    widths=[0.8, 1.6, 1.25, 1.15, 1.2],
    font_size=8.6
)

doc.add_heading("13.2 Add this configuration to the application .kit file", level=2)
add_code(r'''[dependencies]
"omni.kit.livestream.app" = {}
"omni.services.livestream.webrtc" = {}

[settings]
exts."omni.services.transport.server.http".port = 8011

[settings.exts."omni.kit.livestream.app".primaryStream]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49100
streamPort = 47998
targetFps = 30
allowDynamicResize = false
enableEventTracing = true

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49200
streamPort = 48000
targetFps = 30

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49201
streamPort = 48001
targetFps = 30

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49202
streamPort = 48002
targetFps = 30

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49203
streamPort = 48003
targetFps = 30''')
add_callout(
    "Dynamic resize",
    "Disable dynamic resize when spectator streams are used. The Kit documentation states that dynamic resize is not supported with spectators and may reduce streaming performance.",
    "warning"
)

doc.add_heading("13.3 Command-line override alternative", level=2)
add_code(r'''kit.exe "D:\Kit110\apps\YOUR_FACTORY_APP.kit" ^
  --/exts/omni.kit.livestream.app/primaryStream/streamType="webrtc" ^
  --/exts/omni.kit.livestream.app/primaryStream/publicIp="REPLACE_ELASTIC_IP" ^
  --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 ^
  --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998 ^
  --/exts/omni.kit.livestream.app/primaryStream/targetFps=30 ^
  --/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=false ^
  --/exts/omni.kit.livestream.app/spectatorStream/0/streamType="webrtc" ^
  --/exts/omni.kit.livestream.app/spectatorStream/0/publicIp="REPLACE_ELASTIC_IP" ^
  --/exts/omni.kit.livestream.app/spectatorStream/0/signalPort=49200 ^
  --/exts/omni.kit.livestream.app/spectatorStream/0/streamPort=48000 ^
  --/exts/omni.kit.livestream.app/spectatorStream/1/streamType="webrtc" ^
  --/exts/omni.kit.livestream.app/spectatorStream/1/publicIp="REPLACE_ELASTIC_IP" ^
  --/exts/omni.kit.livestream.app/spectatorStream/1/signalPort=49201 ^
  --/exts/omni.kit.livestream.app/spectatorStream/1/streamPort=48001 ^
  --/exts/omni.kit.livestream.app/spectatorStream/2/streamType="webrtc" ^
  --/exts/omni.kit.livestream.app/spectatorStream/2/publicIp="REPLACE_ELASTIC_IP" ^
  --/exts/omni.kit.livestream.app/spectatorStream/2/signalPort=49202 ^
  --/exts/omni.kit.livestream.app/spectatorStream/2/streamPort=48002 ^
  --/exts/omni.kit.livestream.app/spectatorStream/3/streamType="webrtc" ^
  --/exts/omni.kit.livestream.app/spectatorStream/3/publicIp="REPLACE_ELASTIC_IP" ^
  --/exts/omni.kit.livestream.app/spectatorStream/3/signalPort=49203 ^
  --/exts/omni.kit.livestream.app/spectatorStream/3/streamPort=48003''')

# 14 web service
doc.add_heading("14. Configure the browser streaming service", level=1)
doc.add_paragraph(
    "The omni.services.livestream.webrtc extension serves a browser client and automatically discovers primary, spectator and AOV streams. "
    "Its default example uses TCP 8011 and exposes GET /api/stream-config. This is a better match for the React dashboard than storing candidates or channels in S3. [17]"
)
add_numbered([
    "Ensure omni.services.livestream.webrtc is listed in the application dependencies.",
    "Set exts.\"omni.services.transport.server.http\".port = 8011.",
    "Start the Kit application.",
    "From the EC2 instance, open http://localhost:8011.",
    "From an approved client, open http://ELASTIC_IP:8011 for a restricted test.",
    "The web interface should list the primary and spectator streams in a selector.",
    "For production, expose the service through HTTPS/TLS and authentication on port 443. Do not publish unauthenticated HTTP 8011 to the entire Internet."
])
add_code(r'''# Server-side validation
Invoke-RestMethod http://localhost:8011/api/stream-config |
    ConvertTo-Json -Depth 10

# Client-side quick TCP test
Test-NetConnection REPLACE_ELASTIC_IP -Port 8011
Test-NetConnection REPLACE_ELASTIC_IP -Port 49100
Test-NetConnection REPLACE_ELASTIC_IP -Port 49200''')

# 15 Firewall
doc.add_heading("15. Configure Windows Firewall", level=1)
doc.add_paragraph(
    "The EC2 security group and Windows Defender Firewall are separate controls. Both must allow the same ports. Restrict RemoteAddress to approved IPs or CIDRs."
)
add_code(r'''# Elevated PowerShell.
# Replace the examples with actual user public IPs/CIDRs.
$AllowedClients = @(
    "203.0.113.10/32",
    "203.0.113.11/32"
)

New-NetFirewallRule `
  -DisplayName "Isaac Primary WebRTC Signaling" `
  -Direction Inbound -Action Allow -Protocol TCP -LocalPort 49100 `
  -RemoteAddress $AllowedClients

New-NetFirewallRule `
  -DisplayName "Isaac Primary WebRTC Media" `
  -Direction Inbound -Action Allow -Protocol UDP -LocalPort 47998 `
  -RemoteAddress $AllowedClients

New-NetFirewallRule `
  -DisplayName "Isaac Spectator WebRTC Signaling" `
  -Direction Inbound -Action Allow -Protocol TCP -LocalPort 49200-49203 `
  -RemoteAddress $AllowedClients

New-NetFirewallRule `
  -DisplayName "Isaac Spectator WebRTC Media" `
  -Direction Inbound -Action Allow -Protocol UDP -LocalPort 48000-48003 `
  -RemoteAddress $AllowedClients

New-NetFirewallRule `
  -DisplayName "Isaac Web Stream UI API" `
  -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8011 `
  -RemoteAddress $AllowedClients

Get-NetFirewallRule -DisplayName "Isaac*" |
    Get-NetFirewallPortFilter |
    Format-Table''')
add_callout(
    "Multiple remote users",
    "If each user connects from a different residential ISP address, maintaining IP allow-lists becomes fragile. Use a VPN, AWS Client VPN, corporate egress IP, or authenticated TLS gateway rather than opening ports globally.",
    "warning"
)

# 16 Start validate monitor
doc.add_heading("16. Start, validate and monitor the stream", level=1)
doc.add_heading("16.1 Create a repeatable start script", level=2)
add_code(r'''@echo off
setlocal

set KIT_ROOT=D:\Kit110
set APP_KIT=D:\Kit110\apps\YOUR_FACTORY_APP.kit
set PUBLIC_IP=REPLACE_ELASTIC_IP

cd /d "%KIT_ROOT%"

kit.exe "%APP_KIT%" ^
  --/exts/omni.kit.livestream.app/primaryStream/publicIp="%PUBLIC_IP%" ^
  --/exts/omni.kit.livestream.app/primaryStream/targetFps=30

endlocal''')
doc.add_paragraph(
    "Save as D:\\Scripts\\start_factory_stream.bat. Keep the complete multi-stream configuration in the .kit file instead of duplicating every setting in the batch file."
)

doc.add_heading("16.2 Validate listening ports", level=2)
add_code(r'''# Run after Kit reports that the application is loaded.
Get-NetTCPConnection -State Listen |
  Where-Object LocalPort -in 49100,49200,49201,49202,49203,8011 |
  Sort-Object LocalPort |
  Format-Table LocalAddress,LocalPort,State,OwningProcess

Get-NetUDPEndpoint |
  Where-Object LocalPort -in 47998,48000,48001,48002,48003 |
  Sort-Object LocalPort |
  Format-Table LocalAddress,LocalPort,OwningProcess

Invoke-RestMethod http://localhost:8011/api/stream-config |
  ConvertTo-Json -Depth 10''')

doc.add_heading("16.3 Monitor GPU, CPU, RAM and network", level=2)
add_code(r'''# GPU snapshot
nvidia-smi --query-gpu=timestamp,name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,encoder.stats.sessionCount --format=csv

# Continuous GPU monitor
nvidia-smi -l 2

# Process-level view
Get-Process kit -ErrorAction SilentlyContinue |
  Select-Object Id,CPU,WorkingSet64,PrivateMemorySize64,StartTime

# Network counters
Get-NetAdapterStatistics''')
add_bullets([
    "Target 30 FPS first. Increase to 60 only after stable GPU encoding, UDP delivery and acceptable latency.",
    "Measure performance with all spectators connected. Each stream adds encoding, buffer and network overhead.",
    "Reduce rendered pixel count, extra viewports, texture budget or RTX sensors if VRAM approaches the limit.",
    "The g6.2xlarge 32 GiB system RAM can become a bottleneck before the L4 VRAM is exhausted."
])

doc.add_heading("16.4 Client validation sequence", level=2)
add_numbered([
    "Connect User 1 to the primary stream and verify mouse/keyboard control.",
    "Connect User 2 to Spectator 0 and confirm the same framebuffer is visible without control.",
    "Repeat for Spectators 1–3.",
    "Confirm that connecting/disconnecting a spectator does not resize the primary application window.",
    "Confirm each client sustains the intended resolution and frame rate.",
    "Verify that closing RDP does not terminate the Kit application. Use a persistent interactive session or scheduled launch method tested with your application."
])

# 17 Dashboard
doc.add_heading("17. Dashboard integration guidance", level=1)
doc.add_paragraph(
    "For the React dashboard, use the Kit service discovery endpoint instead of S3 candidate/channel objects. The service returns all configured streams and ports."
)
doc.add_heading("17.1 Development flow", level=2)
add_code(r'''GET http://ELASTIC_IP:8011/api/stream-config

Example response shape:
{
  "streams": [
    {
      "name": "Primary App Stream",
      "type": "primary",
      "port": 49100,
      "streamType": "webrtc"
    },
    {
      "name": "Spectator App Stream 0",
      "type": "spectator",
      "port": 49200,
      "streamType": "webrtc"
    }
  ]
}''')
add_bullets([
    "User 1 receives the primary stream entry.",
    "Users 2–5 receive one spectator entry each.",
    "Store user role and selected stream assignment in the application backend or database.",
    "Do not trust a client-side role flag alone; the backend must authorize the assignment.",
    "Do not store ephemeral WebRTC negotiation state in S3."
])

doc.add_heading("17.2 Production browser security", level=2)
add_callout(
    "Mixed-content problem",
    "An HTTPS React dashboard cannot safely embed an HTTP stream UI at http://EC2:8011. Terminate TLS on a reverse proxy or load balancer and expose the stream discovery/UI through HTTPS.",
    "danger"
)
add_bullets([
    "Use HTTPS on port 443.",
    "Authenticate users before issuing a stream assignment.",
    "Use short-lived session tokens.",
    "Restrict direct 49100/47998 and spectator ports to the VPN/proxy network where possible.",
    "Use a TURN service only when direct peer connectivity fails because of NAT/firewall constraints; test before adding complexity."
])

# 18 Hardening
doc.add_heading("18. Hardening, backup and production controls", level=1)
doc.add_heading("18.1 Minimum production controls", level=2)
add_bullets([
    "Replace public RDP with AWS Systems Manager Session Manager or a VPN/bastion.",
    "Restrict security-group sources to trusted CIDRs.",
    "Use an IAM role and remove all static AWS access keys from the instance.",
    "Enable EBS encryption.",
    "Enable S3 Block Public Access and default encryption.",
    "Apply Windows Updates and an approved NVIDIA driver maintenance process.",
    "Create CloudWatch alarms for EC2 status checks, CPU, network and disk capacity.",
    "Back up application configuration to S3 and create an AMI after a validated driver/Kit installation.",
    "Use a dedicated non-personal Windows service account for the application where operationally possible.",
    "Document a rollback AMI before driver or Kit upgrades."
], checked=True)

doc.add_heading("18.2 Backup commands", level=2)
add_code(r'''# Upload application configuration and logs.
$Bucket = "YOUR_BUCKET_NAME"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"

aws s3 sync "D:\Configs" "s3://$Bucket/backups/$Stamp/configs/" --region ap-south-1
aws s3 sync "D:\Logs" "s3://$Bucket/logs/$Stamp/" --region ap-south-1

# Upload the active .kit file.
aws s3 cp "D:\Kit110\apps\YOUR_FACTORY_APP.kit" `
  "s3://$Bucket/configs/YOUR_FACTORY_APP-$Stamp.kit" `
  --region ap-south-1''')

doc.add_heading("18.3 Start-on-logon option", level=2)
doc.add_paragraph(
    "Windows GPU applications may behave differently in Session 0. Prefer an “At logon” scheduled task for a dedicated operator account, then verify WebRTC continues after RDP disconnects."
)
add_code(r'''$Action = New-ScheduledTaskAction `
  -Execute "cmd.exe" `
  -Argument '/c "D:\Scripts\start_factory_stream.bat"'

$Trigger = New-ScheduledTaskTrigger -AtLogOn

$Principal = New-ScheduledTaskPrincipal `
  -UserId "Administrator" `
  -LogonType Interactive `
  -RunLevel Highest

Register-ScheduledTask `
  -TaskName "Start Isaac Factory Stream" `
  -Action $Action `
  -Trigger $Trigger `
  -Principal $Principal''')

# 19 Troubleshooting
doc.add_heading("19. Troubleshooting", level=1)
add_table(
    ["Symptom", "Likely cause", "Action"],
    [
        ["EC2 will not launch", "Quota zero or no capacity in AZ", "Request G/VT quota; choose another AZ; consider g6e/g5 fallback only after compatibility review"],
        ["RDP timeout", "3389 blocked, no EIP, route missing", "Check SG source, Windows route, IGW, EIP association and 2/2 status checks"],
        ["nvidia-smi missing", "Driver not installed or PATH missing", "Locate nvidia-smi.exe; reinstall driver if Device Manager is incorrect"],
        ["GPU Code 43 / license issue", "Gaming driver registration/certificate incomplete", "Reapply registry value, correct GridSwCert file, reboot"],
        ["49100 reachable but black screen", "Kit not fully loaded, wrong public IP, UDP blocked", "Wait for load message; verify publicIp; check SG and Windows UDP rule"],
        ["Primary works, spectators absent", "Spectator config not loaded or port collision", "Check .kit dependency/settings; ensure unique TCP/UDP ports; inspect /api/stream-config"],
        ["Browser UI not reachable", "8011 blocked or service extension disabled", "Enable omni.services.livestream.webrtc; check HTTP port; test localhost first"],
        ["HTTPS dashboard cannot embed stream UI", "Mixed content", "Add TLS reverse proxy and expose HTTPS 443"],
        ["Low FPS / high latency", "Scene complexity, encoder load, CPU/RAM pressure, network loss", "Set 30 FPS, reduce resolution/viewports/sensors, monitor nvidia-smi and RAM, test client network"],
        ["S3 AccessDenied", "IAM role/policy or wrong bucket", "Check aws sts get-caller-identity, instance profile, bucket ARN and region"],
    ],
    widths=[1.55, 2.25, 3.65],
    font_size=7.8
)

doc.add_heading("19.1 Network diagnostics", level=2)
add_code(r'''# On the EC2 server
Get-NetTCPConnection -State Listen | Sort-Object LocalPort
Get-NetUDPEndpoint | Sort-Object LocalPort
Get-NetFirewallRule -Enabled True | Where-Object DisplayName -Like "Isaac*"

# On a Windows client
Test-NetConnection REPLACE_ELASTIC_IP -Port 49100
Test-NetConnection REPLACE_ELASTIC_IP -Port 49200
Test-NetConnection REPLACE_ELASTIC_IP -Port 8011

# Verify the public IP seen by the server
(Invoke-RestMethod -Uri "https://checkip.amazonaws.com").Trim()''')

doc.add_heading("19.2 Reset and cache recovery", level=2)
add_code(r'''cd /d D:\IsaacSim

# Start with clean user configuration.
isaac-sim.bat --reset-user

# Clear caches when a version mismatch or corrupted cache is suspected.
clear_caches.bat

# Re-run warmup after cache clearing.
warmup.bat''')

# 20 Cleanup
doc.add_heading("20. Shutdown, cleanup and cost control", level=1)
add_bullets([
    "Stop the EC2 instance when it is not required. Confirm the application is not performing an active job first.",
    "Create an AMI or EBS snapshot after a stable deployment.",
    "Keep S3 lifecycle rules for old logs and captures.",
    "Release unused Elastic IP addresses.",
    "Terminate test instances that are no longer needed.",
    "Delete unattached EBS volumes and old snapshots only after backup verification.",
    "Remove obsolete security-group rules.",
    "Do not delete the VPC until all dependent ENIs, EIPs, instances and gateways are removed."
], checked=True)
add_callout(
    "Stop versus terminate",
    "Stopping preserves EBS-backed storage but not instance-store data. Terminating can delete the root EBS volume depending on its DeleteOnTermination setting.",
    "warning"
)

# Appendix A
doc.add_page_break()
doc.add_heading("Appendix A — Command reference", level=1)
doc.add_heading("A.1 AWS CLI installation and identity", level=2)
add_code(r'''msiexec.exe /i https://awscli.amazonaws.com/AWSCLIV2.msi /qn
aws --version
aws sts get-caller-identity
aws configure set region ap-south-1''')

doc.add_heading("A.2 S3 transfer commands", level=2)
add_code(r'''aws s3 ls s3://YOUR_BUCKET_NAME/ --region ap-south-1
aws s3 sync "D:\Kit110" s3://YOUR_BUCKET_NAME/packages/kit110/ --region ap-south-1
aws s3 sync s3://YOUR_BUCKET_NAME/packages/kit110/ "D:\Kit110" --region ap-south-1
aws s3 cp "D:\Logs\kit.log" s3://YOUR_BUCKET_NAME/logs/kit.log --region ap-south-1''')

doc.add_heading("A.3 Driver commands", level=2)
add_code(r'''aws s3 sync s3://nvidia-gaming/windows/latest/ C:\NVIDIA --region us-east-1

New-Item -Path "HKLM:\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global" -Force
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global" `
  -Name "vGamingMarketplace" -PropertyType DWord -Value 2 -Force

Invoke-WebRequest `
  -Uri "https://nvidia-gaming.s3.amazonaws.com/GridSwCert-Archive/GridSwCert_2026_03_02.cert" `
  -OutFile "$Env:PUBLIC\Documents\GridSwCert.txt"

Restart-Computer
nvidia-smi''')

doc.add_heading("A.4 Stream health commands", level=2)
add_code(r'''Get-NetTCPConnection -State Listen |
  Where-Object LocalPort -in 49100,49200,49201,49202,49203,8011

Get-NetUDPEndpoint |
  Where-Object LocalPort -in 47998,48000,48001,48002,48003

Invoke-RestMethod http://localhost:8011/api/stream-config |
  ConvertTo-Json -Depth 10

nvidia-smi -l 2''')

# Appendix B config
doc.add_heading("Appendix B — Example multi-user Kit configuration", level=1)
doc.add_paragraph(
    "Copy the following into the custom application .kit file and replace REPLACE_ELASTIC_IP. "
    "If the application already contains dependency or settings sections, merge the keys rather than creating conflicting duplicate tables."
)
add_code(r'''[dependencies]
"omni.kit.livestream.app" = {}
"omni.services.livestream.webrtc" = {}

[settings]
exts."omni.services.transport.server.http".port = 8011

[settings.exts."omni.kit.livestream.app".primaryStream]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49100
streamPort = 47998
targetFps = 30
allowDynamicResize = false
enableEventTracing = true

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49200
streamPort = 48000
targetFps = 30

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49201
streamPort = 48001
targetFps = 30

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49202
streamPort = 48002
targetFps = 30

[[settings.exts."omni.kit.livestream.app".spectatorStream]]
streamType = "webrtc"
publicIp = "REPLACE_ELASTIC_IP"
signalPort = 49203
streamPort = 48003
targetFps = 30''')

# References
doc.add_heading("Appendix C — Official references", level=1)
refs = [
    ("[1] NVIDIA Isaac Sim 6.0 Requirements", "https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html"),
    ("[2] NVIDIA Isaac Sim 6.0 AWS Deployment", "https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_advanced_cloud_setup_aws.html"),
    ("[3] AWS EC2 accelerated computing specifications and regional availability", "https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html"),
    ("[4] AWS EC2 service quotas", "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-resource-limits.html"),
    ("[5] AWS Create a VPC", "https://docs.aws.amazon.com/vpc/latest/userguide/create-vpc.html"),
    ("[6] AWS Internet Gateway and public subnet routing", "https://docs.aws.amazon.com/vpc/latest/userguide/VPC_Internet_Gateway.html"),
    ("[7] AWS VPC security groups", "https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html"),
    ("[8] AWS EC2 key pairs", "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/create-key-pairs.html"),
    ("[9] AWS CLI S3 high-level commands", "https://docs.aws.amazon.com/cli/latest/userguide/cli-services-s3-commands.html"),
    ("[10] AWS Elastic IP addresses", "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/working-with-eips.html"),
    ("[11] Install AWS CLI v2 on Windows", "https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html"),
    ("[12] AWS NVIDIA gaming driver installation", "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/nvidia-gaming-driver.html"),
    ("[13] AWS Attach an EBS volume", "https://docs.aws.amazon.com/ebs/latest/userguide/ebs-attaching-volume.html"),
    ("[14] NVIDIA Isaac Sim 6.0 Workstation Installation", "https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_workstation.html"),
    ("[15] NVIDIA Isaac Sim 6.0 Livestream Clients", "https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/manual_livestream_clients.html"),
    ("[16] NVIDIA Omniverse Kit livestream application extension", "https://docs.omniverse.nvidia.com/kit/docs/omni.kit.livestream.app/latest/Overview.html"),
    ("[17] NVIDIA Kit WebRTC web service extension", "https://docs.omniverse.nvidia.com/kit/docs/omni.services.livestream.webrtc/latest/Overview.html"),
]
for title, url in refs:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.add_run(title + " — ")
    add_hyperlink(p, url, url)

doc.add_paragraph()
p = doc.add_paragraph(style="Small Note")
p.add_run(
    "Accuracy note: AWS instance availability, Marketplace offers, driver versions and service pricing can change. "
    "This runbook was checked against official AWS and NVIDIA documentation available on 14 July 2026. "
    "Re-check the linked source pages before a production change window."
)

# Improve table header repetition and prevent row splitting
for table in doc.tables:
    if table.rows:
        trPr = table.rows[0]._tr.get_or_add_trPr()
        tblHeader = OxmlElement('w:tblHeader')
        tblHeader.set(qn('w:val'), "true")
        trPr.append(tblHeader)
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        cantSplit = OxmlElement('w:cantSplit')
        trPr.append(cantSplit)

# Set metadata
doc.core_properties.title = "AWS EC2 Windows GPU Isaac Kit Multi-User Streaming Runbook"
doc.core_properties.subject = "Full deployment steps for VPC, EC2 GPU, S3, NVIDIA driver and WebRTC streaming"
doc.core_properties.author = "OpenAI"
doc.core_properties.keywords = "AWS, EC2, Windows, NVIDIA L4, Isaac Sim, Omniverse Kit, WebRTC, S3, VPC, multi-user streaming"

doc.save(OUT)
print(f"Created: {OUT}")
print(f"Size: {OUT.stat().st_size/1024:.1f} KiB")
