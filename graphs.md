# Візуалізація графів LangGraph («Health Info»)

## 1. ReAct Agent (із захистами та вузлом HITL)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	safe_tools(safe_tools)
	risky_tool_node(risky_tool_node<hr/><small><em>__interrupt = before</em></small>)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> finalize;
	agent -.-> risky_tool_node;
	agent -.-> safe_tools;
	risky_tool_node -.-> agent;
	risky_tool_node -.-> finalize;
	safe_tools -.-> agent;
	safe_tools -.-> finalize;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```

## 2. Plan-and-Execute Agent

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	executor(executor)
	replanner(replanner)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor --> replanner;
	planner --> executor;
	replanner -.-> __end__;
	replanner -.-> executor;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
