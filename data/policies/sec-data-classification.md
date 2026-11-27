---
doc_id: SEC-POL-005
title: Data Classification and Handling Policy
version: "2.3"
owner: security-governance@acme.com
owner_team: Information Security
approved_by: Mei Lin (CISO)
approval_status: approved
effective_date: 2025-01-01
expiry_date: 2026-12-31
category: security
topic: data-classification
region: global
classification: internal
allowed_roles: ["*"]
allowed_departments: ["*"]
precedence: 50
tags: [data classification, confidential, restricted, data handling, encryption]
url: https://policies.acme.example/security/data-classification
---

# Data Classification and Handling Policy

## Classification Levels
Acme data is classified into four levels: Public, Internal, Confidential, and Restricted. Public data may be shared externally. Internal data is limited to Acme employees and contractors. Confidential data is limited to people with a business need, such as compensation or customer contracts. Restricted data includes personal identifiers, health data, and credentials, and requires the strongest controls.

## Handling Rules
Confidential and Restricted data must be encrypted in transit and at rest. Restricted data must never be shared over email or chat, and must only be stored in approved systems of record.

## Sharing With Third Parties
Sharing Confidential or Restricted data with a third party requires a signed data processing agreement and approval from the data owner.
